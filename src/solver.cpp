// 5-equation quasi-conservative compressible multiphase Euler solver
// Allaire-Clerc-Kokh (2002) / Johnsen-Colonius (2006, 2009)
// Spatial: WENO5-Z (Borges et al. 2008) on primitive vars in uniform core,
//          MUSCL-minmod in stretched buffers and positivity-preserving fallback.
// Riemann: HLLC with exact contact-consistent volume-fraction advection.
// Temporal: 3rd-order SSP-RK3 (Shu-Osher).
// Geometry: s=1 axisymmetric (x, r); s=0 2D planar periodic in y (curtain).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

static constexpr int NV = 6;   // [a1*r1, a2*r2, r*u, r*v, E, a1]
static constexpr int NG = 3;   // ghost cells per side (for WENO5-Z)

// Stiffened-gas EOS parameters (Johnsen & Colonius 2009)
static constexpr double GAMMA1 = 6.68;
static constexpr double PINFTY1 = 4.05e8; // Pa
static constexpr double RHO1_0 = 1000.0;  // kg/m^3

static constexpr double GAMMA2 = 1.4;
static constexpr double PINFTY2 = 0.0;    // Pa
static constexpr double RHO2_0 = 1.2;     // kg/m^3

static constexpr double P0_AMB = 1.0e5;   // Pa
static constexpr double EPS_A = 1.0e-6;   // minimum volume fraction (init & floor)
static constexpr double EPS_A_MIN = 1.0e-7; // internal positivity guard (below EPS_A)

static constexpr double INV_GM1_1 = 1.0 / (GAMMA1 - 1.0);
static constexpr double INV_GM1_2 = 1.0 / (GAMMA2 - 1.0);
static constexpr double GPI_1 = GAMMA1 * PINFTY1 / (GAMMA1 - 1.0);
static constexpr double GPI_2 = GAMMA2 * PINFTY2 / (GAMMA2 - 1.0);

struct Config {
    std::string mode = "axi";          // 1d_contact, 1d_shock, rayleigh, axi, curtain
    std::string curtain_type = "single"; // single, aligned, staggered, aligned3, staggered3
    std::string out_dir = "out";
    int nr = 56;                        // cells per R2 in uniform core
    double r2 = 1.0e-3;                 // reference radius (m)
    double ps_ratio = 353.0;            // ps / p0
    double gamma_w = 1.5;               // target bubble stand-off H2 / R2
    double eta = 0.0;                   // R1 / R2 (0 => single bubble)
    double beta = 2.6;                  // axial center-to-center d / R2
    double lambda_y = 4.0;              // lateral pitch S_y / R2 (curtain)
    double t_end_nd = 6.0;              // dimensionless end time t / t_c*
    double cfl = 0.30;
    double pulse_tau_nd = 0.0;          // 0 => sustained step shock; >0 => exponential decay tau/t_c*
    double shock_offset = 1.0;          // initial shock stand-off upstream of leftmost bubble (in R2)
    double far_extent = 12.0;           // minimum far-field extent (in R2)
    double stretch_q = 1.14;            // geometric stretch factor in buffer
    int n_snaps = 0;                    // number of 2D snapshots to write
    bool dump_axis = false;             // dump axis/wall space-time arrays
    std::string snap_times = "";        // optional comma-separated dimensionless snapshot times
    int print_every = 200;
};

struct Bubble {
    double xc, yc, R;
};

static inline double clamp_a(double a) {
    if (a < EPS_A_MIN) return EPS_A_MIN;
    if (a > 1.0 - EPS_A_MIN) return 1.0 - EPS_A_MIN;
    return a;
}

static inline void eos_mix(double a1, double &gm1, double &gamma, double &pinf) {
    a1 = clamp_a(a1);
    double a2 = 1.0 - a1;
    double inv_gm1 = a1 * INV_GM1_1 + a2 * INV_GM1_2;
    double gpi = a1 * GPI_1 + a2 * GPI_2;
    gm1 = 1.0 / inv_gm1;
    gamma = 1.0 + gm1;
    pinf = gpi * gm1 / gamma;
}

static inline void cons_to_prim(const double *U, double *W, double &c_out) {
    double a1 = clamp_a(U[5]);
    double ar1 = std::max(U[0], 1e-12);
    double ar2 = std::max(U[1], 1e-12);
    double rho = ar1 + ar2;
    double u = U[2] / rho;
    double v = U[3] / rho;
    double gm1, gamma, pinf;
    eos_mix(a1, gm1, gamma, pinf);
    double ke = 0.5 * rho * (u * u + v * v);
    double p = gm1 * (U[4] - ke) - gamma * pinf;
    if (p + pinf < 1.0) p = -pinf + 1.0;
    W[0] = ar1;
    W[1] = ar2;
    W[2] = u;
    W[3] = v;
    W[4] = p;
    W[5] = a1;
    c_out = std::sqrt(std::max(gamma * (p + pinf) / rho, 1.0));
}

static inline double prim_to_pressure_sound(const double *W, double &rho, double &gamma, double &pinf, double &gm1) {
    double a1 = clamp_a(W[5]);
    double ar1 = W[0];
    double ar2 = W[1];
    rho = ar1 + ar2;
    eos_mix(a1, gm1, gamma, pinf);
    double p = W[4];
    return std::sqrt(std::max(gamma * (p + pinf) / std::max(rho, 1e-12), 1.0));
}

static inline void prim_to_cons(const double *W, double *U) {
    double a1 = clamp_a(W[5]);
    double ar1 = W[0];
    double ar2 = W[1];
    double rho = ar1 + ar2;
    double u = W[2];
    double v = W[3];
    double p = W[4];
    double gm1, gamma, pinf;
    eos_mix(a1, gm1, gamma, pinf);
    U[0] = ar1;
    U[1] = ar2;
    U[2] = rho * u;
    U[3] = rho * v;
    U[4] = (p + gamma * pinf) / gm1 + 0.5 * rho * (u * u + v * v);
    U[5] = a1;
}

static inline bool valid_prim(const double *W) {
    if (!std::isfinite(W[0]) || !std::isfinite(W[1]) || !std::isfinite(W[2]) ||
        !std::isfinite(W[3]) || !std::isfinite(W[4]) || !std::isfinite(W[5]))
        return false;
    if (W[5] < EPS_A || W[5] > 1.0 - EPS_A) return false;
    if (W[0] <= 1e-12 || W[1] <= 1e-12) return false;
    double gm1, gamma, pinf;
    eos_mix(W[5], gm1, gamma, pinf);
    if (W[4] + pinf <= 10.0) return false;
    return true;
}

// WENO5-Z left-biased reconstruction at i+1/2 from {f0,f1,f2,f3,f4} = {i-2,i-1,i,i+1,i+2}
static inline double weno5z(double f0, double f1, double f2, double f3, double f4) {
    const double q0 = (2.0 * f0 - 7.0 * f1 + 11.0 * f2) * (1.0 / 6.0);
    const double q1 = (-f1 + 5.0 * f2 + 2.0 * f3) * (1.0 / 6.0);
    const double q2 = (2.0 * f2 + 5.0 * f3 - f4) * (1.0 / 6.0);

    const double c13 = 13.0 / 12.0;
    const double t0a = f0 - 2.0 * f1 + f2;
    const double t0b = f0 - 4.0 * f1 + 3.0 * f2;
    const double b0 = c13 * t0a * t0a + 0.25 * t0b * t0b;

    const double t1a = f1 - 2.0 * f2 + f3;
    const double t1b = f1 - f3;
    const double b1 = c13 * t1a * t1a + 0.25 * t1b * t1b;

    const double t2a = f2 - 2.0 * f3 + f4;
    const double t2b = 3.0 * f2 - 4.0 * f3 + f4;
    const double b2 = c13 * t2a * t2a + 0.25 * t2b * t2b;

    const double tau5 = std::abs(b0 - b2);
    const double eps = 1.0e-40;
    const double r0 = tau5 / (b0 + eps);
    const double r1 = tau5 / (b1 + eps);
    const double r2 = tau5 / (b2 + eps);

    const double a0 = 0.1 * (1.0 + r0 * r0);
    const double a1 = 0.6 * (1.0 + r1 * r1);
    const double a2 = 0.3 * (1.0 + r2 * r2);
    const double sum = a0 + a1 + a2;
    return (a0 * q0 + a1 * q1 + a2 * q2) / sum;
}

static inline double minmod(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (std::abs(a) < std::abs(b)) ? a : b;
}

static inline double muscl_left(double fm, double f0, double fp, double dxm, double dx0, double dxp) {
    double sL = (f0 - fm) / (0.5 * (dxm + dx0));
    double sR = (fp - f0) / (0.5 * (dx0 + dxp));
    return f0 + 0.5 * dx0 * minmod(sL, sR);
}

static inline double muscl_right(double fm, double f0, double fp, double dxm, double dx0, double dxp) {
    double sL = (f0 - fm) / (0.5 * (dxm + dx0));
    double sR = (fp - f0) / (0.5 * (dx0 + dxp));
    return f0 - 0.5 * dx0 * minmod(sL, sR);
}

// HLLC Riemann solver along normal axis (dir=0 for x, dir=1 for r/y)
static inline void hllc_flux(const double *WL, const double *WR, int dir,
                             double *F, double &u_face, double &F_alpha) {
    double rhoL, gL, piL, gm1L;
    double rhoR, gR, piR, gm1R;
    double cL = prim_to_pressure_sound(WL, rhoL, gL, piL, gm1L);
    double cR = prim_to_pressure_sound(WR, rhoR, gR, piR, gm1R);

    double a1L = clamp_a(WL[5]), a1R = clamp_a(WR[5]);
    double pL = WL[4], pR = WR[4];
    double qnL = (dir == 0) ? WL[2] : WL[3];
    double qtL = (dir == 0) ? WL[3] : WL[2];
    double qnR = (dir == 0) ? WR[2] : WR[3];
    double qtR = (dir == 0) ? WR[3] : WR[2];

    double srhoL = std::sqrt(std::max(rhoL, 1e-12)), srhoR = std::sqrt(std::max(rhoR, 1e-12));
    double inv_sr = 1.0 / (srhoL + srhoR);
    double qn_roe = (srhoL * qnL + srhoR * qnR) * inv_sr;
    double c2_roe = (srhoL * cL * cL + srhoR * cR * cR) * inv_sr
                    + 0.5 * (srhoL * srhoR) * inv_sr * inv_sr * (qnR - qnL) * (qnR - qnL);
    double c_roe = std::sqrt(std::max(c2_roe, 1.0));
    double SL = std::min(qnL - cL, qn_roe - c_roe);
    double SR = std::max(qnR + cR, qn_roe + c_roe);

    double dL = rhoL * (SL - qnL);
    double dR = rhoR * (SR - qnR);
    double denom = dL - dR;
    double Sstar;
    if (std::abs(denom) < 1e-12) {
        Sstar = 0.5 * (qnL + qnR);
    } else {
        Sstar = (pR - pL + qnL * dL - qnR * dR) / denom;
    }

    auto make_flux = [&](const double *W, double rho, double g, double pi, double gm1,
                         double qn, double qt, double p, double *FK, double *UK) {
        double E = (p + g * pi) / gm1 + 0.5 * rho * (qn * qn + qt * qt);
        UK[0] = W[0];
        UK[1] = W[1];
        UK[2] = rho * W[2];
        UK[3] = rho * W[3];
        UK[4] = E;
        UK[5] = clamp_a(W[5]);
        FK[0] = W[0] * qn;
        FK[1] = W[1] * qn;
        if (dir == 0) {
            FK[2] = rho * qn * qn + p;
            FK[3] = rho * qn * qt;
        } else {
            FK[2] = rho * qn * qt;
            FK[3] = rho * qn * qn + p;
        }
        FK[4] = (E + p) * qn;
        FK[5] = 0.0;
    };

    if (SL >= 0.0) {
        double UK[NV];
        make_flux(WL, rhoL, gL, piL, gm1L, qnL, qtL, pL, F, UK);
        u_face = qnL;
        F_alpha = a1L * u_face;
    } else if (SR <= 0.0) {
        double UK[NV];
        make_flux(WR, rhoR, gR, piR, gm1R, qnR, qtR, pR, F, UK);
        u_face = qnR;
        F_alpha = a1R * u_face;
    } else if (Sstar >= 0.0) {
        double FL[NV], UL[NV];
        make_flux(WL, rhoL, gL, piL, gm1L, qnL, qtL, pL, FL, UL);
        double sd = SL - Sstar;
        double fac = (std::abs(sd) > 1e-12) ? (SL - qnL) / sd : 1.0;
        double Ustar[NV];
        Ustar[0] = fac * UL[0];
        Ustar[1] = fac * UL[1];
        if (dir == 0) {
            Ustar[2] = fac * rhoL * Sstar;
            Ustar[3] = fac * rhoL * qtL;
        } else {
            Ustar[2] = fac * rhoL * qtL;
            Ustar[3] = fac * rhoL * Sstar;
        }
        double denom_k = SL - qnL;
        double pk_term = (std::abs(denom_k) > 1e-12) ? (pL / denom_k) : 0.0;
        Ustar[4] = fac * (UL[4] + (Sstar - qnL) * (rhoL * Sstar + pk_term));
        Ustar[5] = a1L;
        for (int m = 0; m < 5; ++m) F[m] = FL[m] + SL * (Ustar[m] - UL[m]);
        F[5] = 0.0;
        u_face = Sstar;
        F_alpha = a1L * u_face;
    } else {
        double FR[NV], UR[NV];
        make_flux(WR, rhoR, gR, piR, gm1R, qnR, qtR, pR, FR, UR);
        double sd = SR - Sstar;
        double fac = (std::abs(sd) > 1e-12) ? (SR - qnR) / sd : 1.0;
        double Ustar[NV];
        Ustar[0] = fac * UR[0];
        Ustar[1] = fac * UR[1];
        if (dir == 0) {
            Ustar[2] = fac * rhoR * Sstar;
            Ustar[3] = fac * rhoR * qtR;
        } else {
            Ustar[2] = fac * rhoR * qtR;
            Ustar[3] = fac * rhoR * Sstar;
        }
        double denom_k = SR - qnR;
        double pk_term = (std::abs(denom_k) > 1e-12) ? (pR / denom_k) : 0.0;
        Ustar[4] = fac * (UR[4] + (Sstar - qnR) * (rhoR * Sstar + pk_term));
        Ustar[5] = a1R;
        for (int m = 0; m < 5; ++m) F[m] = FR[m] + SR * (Ustar[m] - UR[m]);
        F[5] = 0.0;
        u_face = Sstar;
        F_alpha = a1R * u_face;
    }
}

// Exact Rankine-Hugoniot post-shock liquid state for shock moving in +x
static void compute_rh_liquid(double ps, double p0, double &rho_s, double &u_s, double &u_sh, double &c0, double &c_s, double &p_ref) {
    c0 = std::sqrt(GAMMA1 * (p0 + PINFTY1) / RHO1_0);
    double Pis = (ps + PINFTY1) / (p0 + PINFTY1);
    rho_s = RHO1_0 * ((GAMMA1 + 1.0) * Pis + (GAMMA1 - 1.0)) / ((GAMMA1 - 1.0) * Pis + (GAMMA1 + 1.0));
    u_sh = c0 * std::sqrt(0.5 * (GAMMA1 + 1.0) / GAMMA1 * (Pis - 1.0) + 1.0);
    u_s = (ps - p0) / (RHO1_0 * u_sh);
    c_s = std::sqrt(GAMMA1 * (ps + PINFTY1) / rho_s);

    // Exact reflected shock pressure off rigid wall (solve u_post_ref = 0)
    // Newton iteration on p_ref > ps
    double pr = ps + rho_s * c_s * u_s;
    for (int it = 0; it < 40; ++it) {
        auto f_and_df = [&](double p, double &f, double &df) {
            double Pi = (p + PINFTY1) / (ps + PINFTY1);
            double dp_coef = 0.5 * (GAMMA1 + 1.0) / GAMMA1;
            double rad = dp_coef * (Pi - 1.0) + 1.0;
            double ush_r = c_s * std::sqrt(rad);
            double dush_dp = c_s * 0.5 / std::sqrt(rad) * dp_coef / (ps + PINFTY1);
            double du = (p - ps) / (rho_s * ush_r);
            double ddu_dp = (ush_r - (p - ps) * dush_dp) / (rho_s * ush_r * ush_r);
            f = du - u_s;
            df = ddu_dp;
        };
        double f, df;
        f_and_df(pr, f, df);
        double step = f / df;
        pr -= step;
        if (std::abs(step) < 1e-6 * pr) break;
    }
    p_ref = pr;
}

static void mkdir_p(const std::string &path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' || i + 1 == path.size()) {
            mkdir(cur.c_str(), 0755);
        }
    }
}

struct Grid {
    int nx = 0, ny = 0;
    int nxt = 0, nyt = 0;
    std::vector<double> dx, dy;   // length nxt, nyt
    std::vector<double> xc, yc;   // length nxt, nyt
    std::vector<uint8_t> unif_x, unif_y; // true if 5-pt stencil is uniform
    double h_fine = 0.0;
    int geom_s = 1; // 1 = axi, 0 = planar 2D
};

static void build_1d_axis(double xmin, double xmax, double fine_lo, double fine_hi,
                          double h, double q, bool stretch_lo, bool stretch_hi,
                          std::vector<double> &dx, std::vector<double> &xc,
                          std::vector<uint8_t> &unif, int &n_in) {
    std::vector<double> widths;
    if (stretch_lo && fine_lo > xmin) {
        std::vector<double> buf;
        double pos = fine_lo;
        double d = h;
        while (pos > xmin) {
            d = std::min(d * q, 0.8 * h * 15.0);
            if (pos - d < xmin) d = pos - xmin;
            if (d < 0.25 * h && !buf.empty()) {
                buf.back() += d;
                pos -= d;
                break;
            }
            buf.push_back(d);
            pos -= d;
        }
        std::reverse(buf.begin(), buf.end());
        for (double w : buf) widths.push_back(w);
    }
    int n_fine = std::max(1, (int)std::round((fine_hi - fine_lo) / h));
    double h_adj = (fine_hi - fine_lo) / n_fine;
    for (int i = 0; i < n_fine; ++i) widths.push_back(h_adj);
    if (stretch_hi && xmax > fine_hi) {
        double pos = fine_hi;
        double d = h_adj;
        while (pos < xmax) {
            d = std::min(d * q, 0.8 * h_adj * 15.0);
            if (pos + d > xmax) d = xmax - pos;
            if (d < 0.25 * h_adj) {
                widths.back() += d;
                pos += d;
                break;
            }
            widths.push_back(d);
            pos += d;
        }
    }
    n_in = (int)widths.size();
    int nt = n_in + 2 * NG;
    dx.assign(nt, 0.0);
    xc.assign(nt, 0.0);
    unif.assign(nt, 0);
    for (int i = 0; i < n_in; ++i) dx[i + NG] = widths[i];
    for (int g = 0; g < NG; ++g) {
        dx[g] = dx[NG];
        dx[n_in + NG + g] = dx[n_in + NG - 1];
    }
    double cur = xmin;
    for (int i = 0; i < n_in; ++i) {
        xc[i + NG] = cur + 0.5 * dx[i + NG];
        cur += dx[i + NG];
    }
    for (int g = 1; g <= NG; ++g) {
        xc[NG - g] = xc[NG - g + 1] - 0.5 * (dx[NG - g] + dx[NG - g + 1]);
        xc[n_in + NG - 1 + g] = xc[n_in + NG - 2 + g] + 0.5 * (dx[n_in + NG - 2 + g] + dx[n_in + NG - 1 + g]);
    }
    for (int i = NG; i < n_in + NG; ++i) {
        bool ok = true;
        double ref = dx[i];
        for (int k = -2; k <= 2; ++k) {
            if (std::abs(dx[i + k] - ref) > 1e-9 * ref) ok = false;
        }
        unif[i] = ok ? 1 : 0;
    }
}

struct Solver {
    Config cfg;
    Grid g;
    std::vector<double> U, U1, U2, RHS;
    std::vector<double> W, C;
    std::vector<double> fx, fy, ufx, ufy, fax, fay; // face buffers (size nxt*nyt*NV etc.)
    std::vector<Bubble> bubbles;

    double ps = 0.0, rho_s = 0.0, u_s = 0.0, u_sh = 0.0, c0 = 0.0, c_s = 0.0, p_ref = 0.0;
    double u_char = 0.0, t_char = 0.0, x_shock0 = 0.0;
    double inflow_U[NV];
    double amb_U[NV];
    double inflow_W[NV];
    double t = 0.0;
    double wall_x = 0.0;

    inline size_t idx(int i, int j) const { return (size_t)j * g.nxt + i; }

    void set_inflow_state(double p_in, double *W_out, double *U_out) const {
        double rho_in, u_in, ush_in, c0_in, cs_in, pr_in;
        if (p_in <= P0_AMB + 1.0) {
            rho_in = RHO1_0; u_in = 0.0;
        } else {
            compute_rh_liquid(p_in, P0_AMB, rho_in, u_in, ush_in, c0_in, cs_in, pr_in);
        }
        W_out[0] = (1.0 - EPS_A) * rho_in;
        W_out[1] = EPS_A * RHO2_0;
        W_out[2] = u_in;
        W_out[3] = 0.0;
        W_out[4] = p_in;
        W_out[5] = 1.0 - EPS_A;
        prim_to_cons(W_out, U_out);
    }

    void setup() {
        ps = cfg.ps_ratio * P0_AMB;
        compute_rh_liquid(ps, P0_AMB, rho_s, u_s, u_sh, c0, c_s, p_ref);
        u_char = std::sqrt(ps / RHO1_0);
        t_char = cfg.r2 * std::sqrt(RHO1_0 / ps);

        double W_amb[NV] = {(1.0 - EPS_A) * RHO1_0, EPS_A * RHO2_0, 0.0, 0.0, P0_AMB, 1.0 - EPS_A};
        prim_to_cons(W_amb, amb_U);
        set_inflow_state(ps, inflow_W, inflow_U);

        double h = cfg.r2 / cfg.nr;
        g.h_fine = h;

        if (cfg.mode == "1d_contact") {
            g.geom_s = 0;
            build_1d_axis(-2.0 * cfg.r2, 2.0 * cfg.r2, -2.0 * cfg.r2, 2.0 * cfg.r2,
                          4.0 * cfg.r2 / cfg.nr, 1.0, false, false, g.dx, g.xc, g.unif_x, g.nx);
            g.ny = 1; g.nyt = 1 + 2 * NG;
            g.dy.assign(g.nyt, g.dx[NG]);
            g.yc.assign(g.nyt, 0.0);
            g.unif_y.assign(g.nyt, 1);
            wall_x = 2.0 * cfg.r2;
        } else if (cfg.mode == "1d_shock") {
            g.geom_s = 0;
            build_1d_axis(-8.0 * cfg.r2, 0.0, -8.0 * cfg.r2, 0.0,
                          h, 1.0, false, false, g.dx, g.xc, g.unif_x, g.nx);
            g.ny = 1; g.nyt = 1 + 2 * NG;
            g.dy.assign(g.nyt, h);
            g.yc.assign(g.nyt, 0.0);
            g.unif_y.assign(g.nyt, 1);
            wall_x = 0.0;
            x_shock0 = -4.0 * cfg.r2;
        } else if (cfg.mode == "rayleigh") {
            g.geom_s = 1;
            double fine = 1.6 * cfg.r2;
            double far = std::max(cfg.far_extent, 16.0) * cfg.r2;
            build_1d_axis(-far, far, -fine, fine, h, cfg.stretch_q, true, true, g.dx, g.xc, g.unif_x, g.nx);
            build_1d_axis(0.0, far, 0.0, fine, h, cfg.stretch_q, false, true, g.dy, g.yc, g.unif_y, g.ny);
            bubbles.push_back({0.0, 0.0, cfg.r2});
            wall_x = far;
        } else if (cfg.mode == "axi") {
            g.geom_s = 1;
            double R2 = cfg.r2;
            double R1 = cfg.eta * R2;
            double x2 = -cfg.gamma_w * R2;
            bubbles.push_back({x2, 0.0, R2});
            double left_edge = x2 - R2;
            double max_R = R2;
            if (cfg.eta > 1e-6) {
                double x1 = x2 - cfg.beta * R2;
                bubbles.push_back({x1, 0.0, R1});
                left_edge = std::min(left_edge, x1 - R1);
                max_R = std::max(R2, R1);
            }
            x_shock0 = left_edge - cfg.shock_offset * R2;
            double fine_x_lo = x_shock0 - 0.5 * R2;
            double fine_r_hi = std::max(1.8 * max_R, 2.0 * R2) + 0.2 * R2;
            double far_x = std::min(fine_x_lo - cfg.far_extent * R2, -16.0 * R2);
            double far_r = std::max(fine_r_hi + cfg.far_extent * R2, 14.0 * R2);

            build_1d_axis(far_x, 0.0, fine_x_lo, 0.0, h, cfg.stretch_q, true, false, g.dx, g.xc, g.unif_x, g.nx);
            build_1d_axis(0.0, far_r, 0.0, fine_r_hi, h, cfg.stretch_q, false, true, g.dy, g.yc, g.unif_y, g.ny);
            wall_x = 0.0;
        } else if (cfg.mode == "curtain") {
            g.geom_s = 0;
            double R2 = cfg.r2;
            double R1 = cfg.eta * R2;
            double Sy = cfg.lambda_y * R2;
            double x2 = -cfg.gamma_w * R2;
            double x1 = x2 - cfg.beta * R2;
            double x0 = x1 - cfg.beta * R2;

            // Periodic domain y in [-Sy/2, Sy/2]
            if (cfg.curtain_type == "single") {
                bubbles.push_back({x2, 0.0, R2});
            } else if (cfg.curtain_type == "aligned") {
                bubbles.push_back({x2, 0.0, R2});
                bubbles.push_back({x1, 0.0, R1});
            } else if (cfg.curtain_type == "staggered") {
                bubbles.push_back({x2, 0.0, R2});
                bubbles.push_back({x1, 0.5 * Sy, R1});
                bubbles.push_back({x1, -0.5 * Sy, R1});
            } else if (cfg.curtain_type == "aligned3") {
                bubbles.push_back({x2, 0.0, R2});
                bubbles.push_back({x1, 0.0, R1});
                bubbles.push_back({x0, 0.0, R1});
            } else if (cfg.curtain_type == "staggered3") {
                bubbles.push_back({x2, 0.0, R2});
                bubbles.push_back({x1, 0.5 * Sy, R1});
                bubbles.push_back({x1, -0.5 * Sy, R1});
                bubbles.push_back({x0, 0.0, R1});
            } else {
                std::cerr << "Unknown curtain_type: " << cfg.curtain_type << "\n";
                std::exit(1);
            }
            double left_edge = x2 - R2;
            for (const auto &b : bubbles) left_edge = std::min(left_edge, b.xc - b.R);
            x_shock0 = left_edge - cfg.shock_offset * R2;
            double fine_x_lo = x_shock0 - 0.5 * R2;
            double far_x = std::min(fine_x_lo - cfg.far_extent * R2, -20.0 * R2);

            build_1d_axis(far_x, 0.0, fine_x_lo, 0.0, h, cfg.stretch_q, true, false, g.dx, g.xc, g.unif_x, g.nx);
            build_1d_axis(-0.5 * Sy, 0.5 * Sy, -0.5 * Sy, 0.5 * Sy, h, 1.0, false, false, g.dy, g.yc, g.unif_y, g.ny);
            wall_x = 0.0;
        } else {
            std::cerr << "Unknown mode: " << cfg.mode << "\n";
            std::exit(1);
        }

        g.nxt = g.nx + 2 * NG;
        g.nyt = g.ny + 2 * NG;
        size_t N = (size_t)g.nxt * g.nyt;
        U.assign(N * NV, 0.0);
        U1.assign(N * NV, 0.0);
        U2.assign(N * NV, 0.0);
        RHS.assign(N * NV, 0.0);
        W.assign(N * NV, 0.0);
        C.assign(N, 0.0);
        fx.assign(N * NV, 0.0);
        fy.assign(N * NV, 0.0);
        ufx.assign(N, 0.0);
        ufy.assign(N, 0.0);
        fax.assign(N, 0.0);
        fay.assign(N, 0.0);

        init_fields();
    }

    void init_fields() {
        double h = g.h_fine;
        double delta = 1.5 * h;
        double ps_amb = ps; // used for rayleigh
        for (int j = NG; j < g.ny + NG; ++j) {
            for (int i = NG; i < g.nx + NG; ++i) {
                double x = g.xc[i], y = g.yc[j];
                double Wloc[NV];
                if (cfg.mode == "1d_contact") {
                    double d = std::abs(x) - 0.5 * cfg.r2;
                    double a2 = EPS_A + (1.0 - 2.0 * EPS_A) * 0.5 * (1.0 - std::tanh(d / (0.04 * cfg.r2)));
                    double a1 = 1.0 - a2;
                    Wloc[0] = a1 * RHO1_0;
                    Wloc[1] = a2 * RHO2_0;
                    Wloc[2] = 100.0;
                    Wloc[3] = 0.0;
                    Wloc[4] = P0_AMB;
                    Wloc[5] = a1;
                } else if (cfg.mode == "1d_shock") {
                    double sh = 0.5 * (1.0 - std::tanh((x - x_shock0) / h));
                    for (int m = 0; m < NV; ++m) {
                        double ambW[NV] = {(1.0 - EPS_A) * RHO1_0, EPS_A * RHO2_0, 0.0, 0.0, P0_AMB, 1.0 - EPS_A};
                        Wloc[m] = ambW[m] + sh * (inflow_W[m] - ambW[m]);
                    }
                } else if (cfg.mode == "rayleigh") {
                    double rad = std::hypot(x, y);
                    double d = rad - cfg.r2;
                    double a2 = EPS_A + (1.0 - 2.0 * EPS_A) * 0.5 * (1.0 - std::tanh(d / delta));
                    double a1 = 1.0 - a2;
                    // Exact Rayleigh/Keller-Miksis equilibrium initial pressure field:
                    // p = p0 inside bubble, p = p_inf + (p0 - p_inf)*(R0/r) in liquid (no startup shock!)
                    double p = (rad <= cfg.r2) ? P0_AMB : (ps_amb + (P0_AMB - ps_amb) * (cfg.r2 / rad));
                    double rho_liq = RHO1_0 * std::pow((p + PINFTY1) / (P0_AMB + PINFTY1), 1.0 / GAMMA1);
                    Wloc[0] = a1 * rho_liq;
                    Wloc[1] = a2 * RHO2_0;
                    Wloc[2] = 0.0;
                    Wloc[3] = 0.0;
                    Wloc[4] = p;
                    Wloc[5] = a1;
                } else {
                    // axi or curtain: smooth bubbles + planar shock at x_shock0
                    double a2 = EPS_A;
                    for (const auto &b : bubbles) {
                        double d = std::hypot(x - b.xc, y - b.yc) - b.R;
                        double ab = EPS_A + (1.0 - 2.0 * EPS_A) * 0.5 * (1.0 - std::tanh(d / delta));
                        a2 = std::max(a2, ab);
                    }
                    double a1 = 1.0 - a2;
                    double sh = 0.5 * (1.0 - std::tanh((x - x_shock0) / h));
                    double p_l = P0_AMB + sh * (inflow_W[4] - P0_AMB);
                    double rho_l = RHO1_0 + sh * (rho_s - RHO1_0);
                    double u_l = sh * u_s;
                    Wloc[0] = a1 * rho_l;
                    Wloc[1] = a2 * RHO2_0;
                    Wloc[2] = u_l;
                    Wloc[3] = 0.0;
                    Wloc[4] = p_l;
                    Wloc[5] = a1;
                }
                prim_to_cons(Wloc, &U[idx(i, j) * NV]);
            }
        }
        apply_bc(U, 0.0);
    }

    void apply_bc(std::vector<double> &Ua, double time_now) {
        // Compute current inflow pressure if Friedlander pulse decay enabled
        double U_in_now[NV];
        if (cfg.pulse_tau_nd > 0.0 && (cfg.mode == "axi" || cfg.mode == "curtain")) {
            double p_now = P0_AMB + (ps - P0_AMB) * std::exp(-time_now / (cfg.pulse_tau_nd * t_char));
            double W_tmp[NV];
            set_inflow_state(p_now, W_tmp, U_in_now);
        } else {
            std::memcpy(U_in_now, inflow_U, sizeof(U_in_now));
        }

        // X boundaries
        #pragma omp parallel for schedule(static)
        for (int j = NG; j < g.ny + NG; ++j) {
            for (int k = 0; k < NG; ++k) {
                double *gl = &Ua[idx(k, j) * NV];
                double *gr = &Ua[idx(g.nx + NG + k, j) * NV];
                if (cfg.mode == "1d_contact") {
                    // periodic
                    std::memcpy(gl, &Ua[idx(g.nx + k, j) * NV], NV * sizeof(double));
                    std::memcpy(gr, &Ua[idx(NG + k, j) * NV], NV * sizeof(double));
                } else if (cfg.mode == "rayleigh") {
                    // zero-gradient outflow both ends
                    std::memcpy(gl, &Ua[idx(NG, j) * NV], NV * sizeof(double));
                    std::memcpy(gr, &Ua[idx(g.nx + NG - 1, j) * NV], NV * sizeof(double));
                } else {
                    // left: shock inflow; right: rigid wall reflection
                    std::memcpy(gl, U_in_now, NV * sizeof(double));
                    const double *src = &Ua[idx(g.nx + NG - 1 - k, j) * NV];
                    std::memcpy(gr, src, NV * sizeof(double));
                    gr[2] = -src[2];
                }
            }
        }
        // Y boundaries (all i including corners)
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < g.nxt; ++i) {
            for (int k = 0; k < NG; ++k) {
                double *gb = &Ua[idx(i, k) * NV];
                double *gt = &Ua[idx(i, g.ny + NG + k) * NV];
                if (g.geom_s == 1) {
                    // r=0: axisymmetric reflection; r=Lr: zero-gradient outflow
                    const double *sb = &Ua[idx(i, NG + (NG - 1 - k)) * NV];
                    std::memcpy(gb, sb, NV * sizeof(double));
                    gb[3] = -sb[3];
                    std::memcpy(gt, &Ua[idx(i, g.ny + NG - 1) * NV], NV * sizeof(double));
                } else {
                    // 2D periodic in y
                    std::memcpy(gb, &Ua[idx(i, g.ny + k) * NV], NV * sizeof(double));
                    std::memcpy(gt, &Ua[idx(i, NG + k) * NV], NV * sizeof(double));
                }
            }
        }
    }

    double compute_dt(const std::vector<double> &Ua) {
        double max_rate = 1e-12;
        #pragma omp parallel for reduction(max:max_rate) schedule(static)
        for (int j = 0; j < g.nyt; ++j) {
            for (int i = 0; i < g.nxt; ++i) {
                size_t id = idx(i, j);
                double c;
                cons_to_prim(&Ua[id * NV], &W[id * NV], c);
                C[id] = c;
                if (i >= NG && i < g.nx + NG && j >= NG && j < g.ny + NG) {
                    double u = std::abs(W[id * NV + 2]);
                    double v = std::abs(W[id * NV + 3]);
                    double rate = (u + c) / g.dx[i] + ((g.ny > 1) ? (v + c) / g.dy[j] : 0.0);
                    if (rate > max_rate) max_rate = rate;
                }
            }
        }
        return cfg.cfl / max_rate;
    }

    double last_max_rate = 0.0;

    void compute_rhs(std::vector<double> &Ua, std::vector<double> &R, double time_now, bool calc_rate = false) {
        apply_bc(Ua, time_now);
        // Convert to primitive
        double max_rate = 1e-12;
        if (calc_rate) {
            #pragma omp parallel for reduction(max:max_rate) schedule(static)
            for (int j = 0; j < g.nyt; ++j) {
                for (int i = 0; i < g.nxt; ++i) {
                    size_t id = idx(i, j);
                    double c;
                    cons_to_prim(&Ua[id * NV], &W[id * NV], c);
                    C[id] = c;
                    if (i >= NG && i < g.nx + NG && j >= NG && j < g.ny + NG) {
                        double u = std::abs(W[id * NV + 2]);
                        double v = std::abs(W[id * NV + 3]);
                        double rate = (u + c) / g.dx[i] + ((g.ny > 1) ? (v + c) / g.dy[j] : 0.0);
                        if (rate > max_rate) max_rate = rate;
                    }
                }
            }
            last_max_rate = max_rate;
        } else {
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < g.nyt; ++j) {
                for (int i = 0; i < g.nxt; ++i) {
                    size_t id = idx(i, j);
                    double c;
                    cons_to_prim(&Ua[id * NV], &W[id * NV], c);
                    C[id] = c;
                }
            }
        }

        // X-direction face fluxes: interface i+1/2 between i and i+1, for i in [NG-1, nx+NG-1]
        #pragma omp parallel for schedule(static)
        for (int j = NG; j < g.ny + NG; ++j) {
            for (int i = NG - 1; i < g.nx + NG; ++i) {
                double WL[NV], WR[NV];
                bool use_weno_L = (g.unif_x[i] != 0);
                if (use_weno_L) {
                    double amin = W[idx(i - 2, j) * NV + 5], amax = amin;
                    double pmin = W[idx(i - 2, j) * NV + 4], pmax = pmin;
                    for (int k = -1; k <= 2; ++k) {
                        double av = W[idx(i + k, j) * NV + 5], pv = W[idx(i + k, j) * NV + 4];
                        amin = std::min(amin, av); amax = std::max(amax, av);
                        pmin = std::min(pmin, pv); pmax = std::max(pmax, pv);
                    }
                    if ((amax - amin > 0.05) && (pmax > 8.0 * std::max(pmin, 1.0e4))) use_weno_L = false;
                }
                bool use_weno_R = (g.unif_x[i + 1] != 0);
                if (use_weno_R) {
                    double amin = W[idx(i - 1, j) * NV + 5], amax = amin;
                    double pmin = W[idx(i - 1, j) * NV + 4], pmax = pmin;
                    for (int k = 0; k <= 3; ++k) {
                        double av = W[idx(i + k, j) * NV + 5], pv = W[idx(i + k, j) * NV + 4];
                        amin = std::min(amin, av); amax = std::max(amax, av);
                        pmin = std::min(pmin, pv); pmax = std::max(pmax, pv);
                    }
                    if ((amax - amin > 0.05) && (pmax > 8.0 * std::max(pmin, 1.0e4))) use_weno_R = false;
                }
                if (use_weno_L) {
                    for (int m = 0; m < NV; ++m) {
                        WL[m] = weno5z(W[idx(i - 2, j) * NV + m], W[idx(i - 1, j) * NV + m],
                                       W[idx(i, j) * NV + m],     W[idx(i + 1, j) * NV + m],
                                       W[idx(i + 2, j) * NV + m]);
                    }
                    if (!valid_prim(WL)) use_weno_L = false;
                }
                if (!use_weno_L) {
                    for (int m = 0; m < NV; ++m) {
                        WL[m] = muscl_left(W[idx(i - 1, j) * NV + m], W[idx(i, j) * NV + m],
                                           W[idx(i + 1, j) * NV + m], g.dx[i - 1], g.dx[i], g.dx[i + 1]);
                    }
                    if (!valid_prim(WL)) {
                        std::memcpy(WL, &W[idx(i, j) * NV], NV * sizeof(double));
                    }
                }

                if (use_weno_R) {
                    for (int m = 0; m < NV; ++m) {
                        WR[m] = weno5z(W[idx(i + 3, j) * NV + m], W[idx(i + 2, j) * NV + m],
                                       W[idx(i + 1, j) * NV + m], W[idx(i, j) * NV + m],
                                       W[idx(i - 1, j) * NV + m]);
                    }
                    if (!valid_prim(WR)) use_weno_R = false;
                }
                if (!use_weno_R) {
                    for (int m = 0; m < NV; ++m) {
                        WR[m] = muscl_right(W[idx(i, j) * NV + m], W[idx(i + 1, j) * NV + m],
                                            W[idx(i + 2, j) * NV + m], g.dx[i], g.dx[i + 1], g.dx[i + 2]);
                    }
                    if (!valid_prim(WR)) {
                        std::memcpy(WR, &W[idx(i + 1, j) * NV], NV * sizeof(double));
                    }
                }

                size_t id = idx(i, j);
                hllc_flux(WL, WR, 0, &fx[id * NV], ufx[id], fax[id]);
            }
        }

        // Y-direction face fluxes (if ny > 1): interface j+1/2 between j and j+1
        if (g.ny > 1) {
            #pragma omp parallel for schedule(static)
            for (int j = NG - 1; j < g.ny + NG; ++j) {
                for (int i = NG; i < g.nx + NG; ++i) {
                    double WL[NV], WR[NV];
                    bool use_weno_L = (g.unif_y[j] != 0);
                    if (use_weno_L) {
                        double amin = W[idx(i, j - 2) * NV + 5], amax = amin;
                        double pmin = W[idx(i, j - 2) * NV + 4], pmax = pmin;
                        for (int k = -1; k <= 2; ++k) {
                            double av = W[idx(i, j + k) * NV + 5], pv = W[idx(i, j + k) * NV + 4];
                            amin = std::min(amin, av); amax = std::max(amax, av);
                            pmin = std::min(pmin, pv); pmax = std::max(pmax, pv);
                        }
                        if ((amax - amin > 0.05) && (pmax > 8.0 * std::max(pmin, 1.0e4))) use_weno_L = false;
                    }
                    bool use_weno_R = (g.unif_y[j + 1] != 0);
                    if (use_weno_R) {
                        double amin = W[idx(i, j - 1) * NV + 5], amax = amin;
                        double pmin = W[idx(i, j - 1) * NV + 4], pmax = pmin;
                        for (int k = 0; k <= 3; ++k) {
                            double av = W[idx(i, j + k) * NV + 5], pv = W[idx(i, j + k) * NV + 4];
                            amin = std::min(amin, av); amax = std::max(amax, av);
                            pmin = std::min(pmin, pv); pmax = std::max(pmax, pv);
                        }
                        if ((amax - amin > 0.05) && (pmax > 8.0 * std::max(pmin, 1.0e4))) use_weno_R = false;
                    }
                    if (use_weno_L) {
                        for (int m = 0; m < NV; ++m) {
                            WL[m] = weno5z(W[idx(i, j - 2) * NV + m], W[idx(i, j - 1) * NV + m],
                                           W[idx(i, j) * NV + m],     W[idx(i, j + 1) * NV + m],
                                           W[idx(i, j + 2) * NV + m]);
                        }
                        if (!valid_prim(WL)) use_weno_L = false;
                    }
                    if (!use_weno_L) {
                        for (int m = 0; m < NV; ++m) {
                            WL[m] = muscl_left(W[idx(i, j - 1) * NV + m], W[idx(i, j) * NV + m],
                                               W[idx(i, j + 1) * NV + m], g.dy[j - 1], g.dy[j], g.dy[j + 1]);
                        }
                        if (!valid_prim(WL)) {
                            std::memcpy(WL, &W[idx(i, j) * NV], NV * sizeof(double));
                        }
                    }

                    if (use_weno_R) {
                        for (int m = 0; m < NV; ++m) {
                            WR[m] = weno5z(W[idx(i, j + 3) * NV + m], W[idx(i, j + 2) * NV + m],
                                           W[idx(i, j + 1) * NV + m], W[idx(i, j) * NV + m],
                                           W[idx(i, j - 1) * NV + m]);
                        }
                        if (!valid_prim(WR)) use_weno_R = false;
                    }
                    if (!use_weno_R) {
                        for (int m = 0; m < NV; ++m) {
                            WR[m] = muscl_right(W[idx(i, j) * NV + m], W[idx(i, j + 1) * NV + m],
                                                W[idx(i, j + 2) * NV + m], g.dy[j], g.dy[j + 1], g.dy[j + 2]);
                        }
                        if (!valid_prim(WR)) {
                            std::memcpy(WR, &W[idx(i, j + 1) * NV], NV * sizeof(double));
                        }
                    }

                    size_t id = idx(i, j);
                    hllc_flux(WL, WR, 1, &fy[id * NV], ufy[id], fay[id]);
                }
            }
        }

        // Assemble RHS
        #pragma omp parallel for schedule(static)
        for (int j = NG; j < g.ny + NG; ++j) {
            double inv_dy = 1.0 / g.dy[j];
            for (int i = NG; i < g.nx + NG; ++i) {
                double inv_dx = 1.0 / g.dx[i];
                size_t id = idx(i, j);
                size_t il = idx(i - 1, j);
                const double *Wc = &W[id * NV];
                const double *Uc = &Ua[id * NV];
                double *rc = &R[id * NV];

                for (int m = 0; m < 5; ++m) {
                    rc[m] = -(fx[id * NV + m] - fx[il * NV + m]) * inv_dx;
                }
                double a1c = clamp_a(Uc[5]);
                rc[5] = -(fax[id] - fax[il]) * inv_dx + a1c * (ufx[id] - ufx[il]) * inv_dx;

                if (g.ny > 1) {
                    size_t jd = idx(i, j - 1);
                    if (g.geom_s == 1) {
                        double rj = g.yc[j];
                        double r_lo = rj - 0.5 * g.dy[j];
                        double r_hi = rj + 0.5 * g.dy[j];
                        double inv_rdy = 1.0 / (rj * g.dy[j]);
                        for (int m = 0; m < 5; ++m) {
                            rc[m] -= (r_hi * fy[id * NV + m] - r_lo * fy[jd * NV + m]) * inv_rdy;
                        }
                        rc[3] += Wc[4] / rj;
                    } else {
                        for (int m = 0; m < 5; ++m) {
                            rc[m] -= (fy[id * NV + m] - fy[jd * NV + m]) * inv_dy;
                        }
                    }
                    rc[5] += -(fay[id] - fay[jd]) * inv_dy + a1c * (ufy[id] - ufy[jd]) * inv_dy;
                }
            }
        }
    }

    void enforce_positivity(std::vector<double> &Ua) {
        #pragma omp parallel for schedule(static)
        for (int j = NG; j < g.ny + NG; ++j) {
            for (int i = NG; i < g.nx + NG; ++i) {
                size_t id = idx(i, j);
                double *u = &Ua[id * NV];
                if (u[5] < EPS_A_MIN) u[5] = EPS_A_MIN;
                if (u[5] > 1.0 - EPS_A_MIN) u[5] = 1.0 - EPS_A_MIN;
                if (u[0] < 1.0e-12) u[0] = 1.0e-12;
                if (u[1] < 1.0e-12) u[1] = 1.0e-12;
            }
        }
    }

    void step_rk3(double &dt, double t_end) {
        size_t N = (size_t)g.nxt * g.nyt * NV;
        // Stage 1: compute RHS(U) and exact CFL max_rate in one pass!
        compute_rhs(U, RHS, t, true);
        dt = cfg.cfl / last_max_rate;
        if (t + dt > t_end) dt = t_end - t;
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < N; ++k) U1[k] = U[k] + dt * RHS[k];
        enforce_positivity(U1);

        // Stage 2: U2 = 3/4 U + 1/4 (U1 + dt * RHS(U1))
        compute_rhs(U1, RHS, t + dt, false);
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < N; ++k) U2[k] = 0.75 * U[k] + 0.25 * (U1[k] + dt * RHS[k]);
        enforce_positivity(U2);

        // Stage 3: U = 1/3 U + 2/3 (U2 + dt * RHS(U2))
        compute_rhs(U2, RHS, t + 0.5 * dt, false);
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < N; ++k) U[k] = (1.0 / 3.0) * U[k] + (2.0 / 3.0) * (U2[k] + dt * RHS[k]);
        enforce_positivity(U);
        t += dt;
    }

    void write_snapshot(const std::string &path) {
        // Save full physical interior fields [p, rho, schlieren, a2, u, v] as float32
        std::ofstream ofs(path, std::ios::binary);
        int32_t nx = g.nx, ny = g.ny;
        ofs.write((char *)&nx, 4);
        ofs.write((char *)&ny, 4);
        double t_nd = t / t_char;
        ofs.write((char *)&t_nd, 8);
        std::vector<float> buf(g.nx);
        for (int i = NG; i < g.nx + NG; ++i) buf[i - NG] = (float)(g.xc[i] / cfg.r2);
        ofs.write((char *)buf.data(), g.nx * sizeof(float));
        buf.resize(g.ny);
        for (int j = NG; j < g.ny + NG; ++j) buf[j - NG] = (float)(g.yc[j] / cfg.r2);
        ofs.write((char *)buf.data(), g.ny * sizeof(float));

        apply_bc(U, t);
        std::vector<float> fld((size_t)nx * ny * 6);
        std::vector<double> rho_all((size_t)g.nxt * g.nyt);
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < g.nyt; ++j) {
            for (int i = 0; i < g.nxt; ++i) {
                size_t id = idx(i, j);
                double c;
                cons_to_prim(&U[id * NV], &W[id * NV], c);
                rho_all[id] = W[id * NV + 0] + W[id * NV + 1];
            }
        }
        size_t stride = (size_t)nx * ny;
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int ii = i + NG, jj = j + NG;
                size_t id = idx(ii, jj);
                size_t oi = (size_t)j * nx + i;
                double p = W[id * NV + 4];
                double rho = rho_all[id];
                double drdx = (rho_all[idx(ii + 1, jj)] - rho_all[idx(ii - 1, jj)]) / (g.dx[ii] + 0.5 * (g.dx[ii + 1] + g.dx[ii - 1]));
                double drdy = (ny > 1) ? (rho_all[idx(ii, jj + 1)] - rho_all[idx(ii, jj - 1)]) / (g.dy[jj] + 0.5 * (g.dy[jj + 1] + g.dy[jj - 1])) : 0.0;
                double sch = std::hypot(drdx, drdy) / std::max(rho, 1e-6);
                fld[0 * stride + oi] = (float)(p / ps);
                fld[1 * stride + oi] = (float)(rho / RHO1_0);
                fld[2 * stride + oi] = (float)(sch * cfg.r2);
                fld[3 * stride + oi] = (float)(1.0 - W[id * NV + 5]);
                fld[4 * stride + oi] = (float)(W[id * NV + 2] / u_char);
                fld[5 * stride + oi] = (float)(W[id * NV + 3] / u_char);
            }
        }
        ofs.write((char *)fld.data(), fld.size() * sizeof(float));
    }

    void run() {
        mkdir_p(cfg.out_dir);
        double t_end = cfg.t_end_nd * t_char;
        if (cfg.mode == "1d_contact") {
            t_end = 4.0 * cfg.r2 / 100.0; // 1 full period at 100 m/s
        } else if (cfg.mode == "1d_shock") {
            t_end = 8.0 * cfg.r2 / u_sh;
        } else if (cfg.mode == "rayleigh") {
            // Classical Rayleigh collapse time ~ 0.915 * R0 * sqrt(rho/p_inf)
            t_end = 1.15 * cfg.r2 * std::sqrt(RHO1_0 / ps);
        }

        // Snapshot target times
        std::vector<double> snap_t;
        if (!cfg.snap_times.empty()) {
            std::stringstream ss(cfg.snap_times);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) snap_t.push_back(std::stod(tok) * t_char);
            }
        } else if (cfg.n_snaps > 0) {
            for (int k = 0; k < cfg.n_snaps; ++k) {
                snap_t.push_back(t_end * k / std::max(1, cfg.n_snaps - 1));
            }
        }
        size_t next_snap = 0;

        // Time-series logging
        std::vector<double> ts_t, ts_Vtot, ts_V1, ts_V2, ts_pw_ctr, ts_pw_max, ts_pw_max_r;
        std::vector<double> ts_Fw, ts_xp2, ts_xd2, ts_ujet2, ts_umax_axis;
        std::vector<float> wall_hist; // flattened [n_times, ny]
        std::vector<float> axis_p_hist, axis_a_hist; // flattened [n_times, nx_fine]
        std::vector<int> axis_i_list;
        if (cfg.dump_axis) {
            for (int i = NG; i < g.nx + NG; ++i) {
                if (g.xc[i] >= -10.0 * cfg.r2) axis_i_list.push_back(i);
            }
        }

        double V2_0 = (g.geom_s == 1) ? (4.0 / 3.0 * M_PI * std::pow(cfg.r2, 3)) : (M_PI * cfg.r2 * cfg.r2);
        double V1_0 = (cfg.eta > 1e-6) ? ((g.geom_s == 1) ? (4.0 / 3.0 * M_PI * std::pow(cfg.eta * cfg.r2, 3)) : (M_PI * std::pow(cfg.eta * cfg.r2, 2))) : 0.0;
        double x_mid0 = (cfg.eta > 1e-6) ? ((-cfg.gamma_w - 0.5 * cfg.beta) * cfg.r2) : -1e9;
        // Shift separator slightly toward smaller bubble
        if (cfg.eta > 1e-6) {
            double x2 = -cfg.gamma_w * cfg.r2;
            double x1 = x2 - cfg.beta * cfg.r2;
            double gap = (x2 - cfg.r2) - (x1 + cfg.eta * cfg.r2);
            x_mid0 = x1 + cfg.eta * cfg.r2 + 0.5 * gap;
        }
        // Track j index for centerline (r=0 in axi, y=0 in curtain)
        int j_ctr = NG;
        if (g.geom_s == 0) {
            double best = 1e99;
            for (int j = NG; j < g.ny + NG; ++j) {
                if (std::abs(g.yc[j]) < best) { best = std::abs(g.yc[j]); j_ctr = j; }
            }
        }

        double log_interval = t_end / 1200.0;
        double next_log = 0.0;
        int wall_i = g.nx + NG - 1;

        double pw_max_center = 0.0, pw_max_global = 0.0, pw_max_r = 0.0, pw_max_t = 0.0;
        double ujet2_max = 0.0, umax_axis_all = 0.0;
        double V1_min = 1e99, V2_min = 1e99, t_c1 = 0.0, t_c2 = 0.0;
        std::vector<double> pw_peak_r(g.ny, 0.0);
        std::vector<double> Iw_r(g.ny, 0.0);
        std::vector<double> Ew_r(g.ny, 0.0);
        std::vector<double> Ew_exc_r(g.ny, 0.0);
        double prev_t = 0.0;
        double prev_xp2 = 0.0;
        bool has_prev_xp2 = false;
        std::vector<double> prev_pw(g.ny, P0_AMB);

        double t_wall_start = omp_get_wtime();
        int step = 0;

        auto sample_diag = [&](double t_now, bool force_log) {
            bool do_log = force_log || (t_now >= next_log);
            // Fast 1D wall diagnostics EVERY step (accurate peaks and impulses!)
            double dt_seg = t_now - prev_t;
            double pw_mg = 0.0, pw_mr = 0.0, Fw = 0.0, pw_ctr = P0_AMB;
            for (int j = NG; j < g.ny + NG; ++j) {
                int jj = j - NG;
                double c_dummy, Ww[NV];
                cons_to_prim(&U[idx(wall_i, j) * NV], Ww, c_dummy);
                double pw = Ww[4];
                if (j == j_ctr) pw_ctr = pw;
                if (pw > pw_mg) { pw_mg = pw; pw_mr = g.yc[j]; }
                if (pw > pw_peak_r[jj]) pw_peak_r[jj] = pw;
                double dA = (g.geom_s == 1) ? (2.0 * M_PI * g.yc[j] * g.dy[j]) : g.dy[j];
                Fw += (pw - P0_AMB) * dA;
                if (dt_seg > 0.0) {
                    double p_avg = 0.5 * (pw + prev_pw[jj]);
                    double ex = std::max(p_avg - p_ref, 0.0);
                    Iw_r[jj] += ex * dt_seg;
                    Ew_r[jj] += (p_avg - P0_AMB) * (p_avg - P0_AMB) / (RHO1_0 * c0) * dt_seg;
                    Ew_exc_r[jj] += ex * ex / (RHO1_0 * c0) * dt_seg;
                }
                prev_pw[jj] = pw;
            }
            if (pw_ctr > pw_max_center) pw_max_center = pw_ctr;
            if (pw_mg > pw_max_global) {
                pw_max_global = pw_mg;
                pw_max_r = pw_mr;
                pw_max_t = t_now;
            }
            prev_t = t_now;

            if (!do_log) return;

            // Volume tracking & axis diagnostics at log instants (~1200 samples)
            double Vtot = 0.0, V1 = 0.0, V2 = 0.0;
            #pragma omp parallel for reduction(+:Vtot,V1,V2) schedule(static)
            for (int j = NG; j < g.ny + NG; ++j) {
                double dA = (g.geom_s == 1) ? (2.0 * M_PI * g.yc[j] * g.dy[j]) : g.dy[j];
                for (int i = NG; i < g.nx + NG; ++i) {
                    double a2 = 1.0 - clamp_a(U[idx(i, j) * NV + 5]);
                    if (a2 > 0.01) {
                        double dv = a2 * g.dx[i] * dA;
                        Vtot += dv;
                        if ((cfg.mode == "axi" || cfg.mode == "curtain") && cfg.eta > 1e-6) {
                            if (g.xc[i] > x_mid0) V2 += dv;
                            else V1 += dv;
                        } else {
                            V2 += dv;
                        }
                    }
                }
            }
            if (V2 < V2_min) { V2_min = V2; t_c2 = t_now; }
            if (cfg.eta > 1e-6 && V1 < V1_min) { V1_min = V1; t_c1 = t_now; }

            // Centerline jet velocity & bubble endpoints (only 1D row j_ctr!)
            double umax_loc = 0.0;
            double xp2 = 0.0, xd2 = 0.0;
            bool found2 = false;
            for (int i = NG; i < g.nx + NG; ++i) {
                size_t id = idx(i, j_ctr);
                double a2 = 1.0 - clamp_a(U[id * NV + 5]);
                if (g.xc[i] > x_mid0 && g.xc[i] < 0.0) {
                    if (a2 > 0.05 && a2 < 0.95) {
                        double rho = std::max(U[id * NV + 0] + U[id * NV + 1], 1e-12);
                        double u = U[id * NV + 2] / rho;
                        if (u > umax_loc) umax_loc = u;
                    }
                    if (a2 >= 0.5) {
                        if (!found2) { xp2 = g.xc[i]; found2 = true; }
                        xd2 = g.xc[i];
                    }
                }
            }
            if (umax_loc > umax_axis_all) umax_axis_all = umax_loc;

            double ujet = 0.0;
            if (found2 && has_prev_xp2 && !ts_t.empty() && t_now > ts_t.back() * t_char) {
                ujet = (xp2 - prev_xp2) / (t_now - ts_t.back() * t_char);
                if (ujet > 0.0 && ujet < 15.0 * u_char && ujet > ujet2_max) {
                    ujet2_max = ujet;
                }
            }
            prev_xp2 = xp2;
            has_prev_xp2 = found2;

            ts_t.push_back(t_now / t_char);
            ts_Vtot.push_back(Vtot / (V2_0 + V1_0));
            ts_V1.push_back(V1_0 > 0 ? V1 / V1_0 : 0.0);
            ts_V2.push_back(V2 / V2_0);
            ts_pw_ctr.push_back(pw_ctr / ps);
            ts_pw_max.push_back(pw_mg / ps);
            ts_pw_max_r.push_back(pw_mr / cfg.r2);
            ts_Fw.push_back(Fw);
            ts_xp2.push_back(found2 ? xp2 / cfg.r2 : 0.0);
            ts_xd2.push_back(found2 ? xd2 / cfg.r2 : 0.0);
            ts_ujet2.push_back(ujet / u_char);
            ts_umax_axis.push_back(umax_loc / u_char);

            if (cfg.dump_axis) {
                for (int j = NG; j < g.ny + NG; ++j)
                    wall_hist.push_back((float)(prev_pw[j - NG] / ps));
                for (int i : axis_i_list) {
                    double c_d, Wa[NV];
                    cons_to_prim(&U[idx(i, j_ctr) * NV], Wa, c_d);
                    axis_p_hist.push_back((float)(Wa[4] / ps));
                    axis_a_hist.push_back((float)(1.0 - Wa[5]));
                }
            }
            next_log = t_now + log_interval;
        };

        sample_diag(0.0, true);
        while (next_snap < snap_t.size() && snap_t[next_snap] <= 1e-12) {
            char fname[256];
            std::snprintf(fname, sizeof(fname), "%s/snap_%03zu.bin", cfg.out_dir.c_str(), next_snap);
            write_snapshot(fname);
            next_snap++;
        }

        while (t < t_end - 1e-15) {
            double t_lim = t_end;
            if (next_snap < snap_t.size() && snap_t[next_snap] < t_lim) {
                t_lim = snap_t[next_snap];
            }
            double dt = 0.0;
            step_rk3(dt, t_lim);
            step++;
            sample_diag(t, t >= t_end - 1e-15);
            if (next_snap < snap_t.size() && std::abs(t - snap_t[next_snap]) <= 1e-12 * std::max(1.0, t_end)) {
                char fname[256];
                std::snprintf(fname, sizeof(fname), "%s/snap_%03zu.bin", cfg.out_dir.c_str(), next_snap);
                write_snapshot(fname);
                next_snap++;
            }
            if (cfg.print_every > 0 && step % cfg.print_every == 0) {
                std::cout << "[step " << step << "] t*=" << std::fixed << std::setprecision(3) << t / t_char
                          << " / " << cfg.t_end_nd << " pw_max/ps=" << pw_max_global / ps << "\n";
            }
        }
        double elapsed = omp_get_wtime() - t_wall_start;

        // Compute contact/shock test metrics
        double contact_p_err = 0.0, shock_p_err = 0.0, num_ush = 0.0;
        if (cfg.mode == "1d_contact") {
            for (int i = NG; i < g.nx + NG; ++i) {
                double c; double Wl[NV];
                cons_to_prim(&U[idx(i, NG) * NV], Wl, c);
                contact_p_err = std::max(contact_p_err, std::abs(Wl[4] - P0_AMB) / P0_AMB);
            }
        } else if (cfg.mode == "1d_shock") {
            double c; double Ww[NV];
            cons_to_prim(&U[idx(wall_i, NG) * NV], Ww, c);
            shock_p_err = std::abs(Ww[4] - p_ref) / p_ref;
            num_ush = u_sh;
        }

        // Write time_series.csv
        {
            std::ofstream ofs(cfg.out_dir + "/time_series.csv");
            ofs << std::setprecision(9);
            ofs << "t_nd,V_tot,V1,V2,pw_ctr_ps,pw_max_ps,pw_max_r,Fw,xp2,xd2,ujet2_uc,umax_axis_uc\n";
            for (size_t k = 0; k < ts_t.size(); ++k) {
                ofs << ts_t[k] << "," << ts_Vtot[k] << "," << ts_V1[k] << "," << ts_V2[k] << ","
                    << ts_pw_ctr[k] << "," << ts_pw_max[k] << "," << ts_pw_max_r[k] << ","
                    << ts_Fw[k] << "," << ts_xp2[k] << "," << ts_xd2[k] << ","
                    << ts_ujet2[k] << "," << ts_umax_axis[k] << "\n";
            }
        }

        // Write wall_profile.csv & integrate metrics over localized impact zone
        // (|y| <= 4.0*R2 for axisymmetric so integrals are domain-independent; full pitch for curtain)
        double Iw_int = 0.0, Ew_int = 0.0, Ew_exc_int = 0.0, r_dam = 0.0;
        {
            std::ofstream ofs(cfg.out_dir + "/wall_profile.csv");
            ofs << std::setprecision(9);
            ofs << "r_nd,pw_peak_ps,Iw,Ew,Ew_exc\n";
            for (int j = 0; j < g.ny; ++j) {
                double y = g.yc[j + NG];
                double dA = (g.geom_s == 1) ? (2.0 * M_PI * y * g.dy[j + NG]) : g.dy[j + NG];
                if (g.geom_s == 0 || std::abs(y) <= 4.0 * cfg.r2) {
                    Iw_int += Iw_r[j] * dA;
                    Ew_int += Ew_r[j] * dA;
                    Ew_exc_int += Ew_exc_r[j] * dA;
                }
                if (pw_peak_r[j] > 4.0 * p_ref && std::abs(y) / cfg.r2 > r_dam) {
                    r_dam = std::abs(y) / cfg.r2;
                }
                ofs << y / cfg.r2 << "," << pw_peak_r[j] / ps << ","
                    << Iw_r[j] << "," << Ew_r[j] << "," << Ew_exc_r[j] << "\n";
            }
        }

        if (cfg.dump_axis) {
            std::ofstream ofs(cfg.out_dir + "/axis_wall_hist.bin", std::ios::binary);
            int32_t nt = (int32_t)ts_t.size();
            int32_t ny_w = g.ny;
            int32_t nx_a = (int32_t)axis_i_list.size();
            ofs.write((char *)&nt, 4);
            ofs.write((char *)&ny_w, 4);
            ofs.write((char *)&nx_a, 4);
            std::vector<float> tmp(nt);
            for (int k = 0; k < nt; ++k) tmp[k] = (float)ts_t[k];
            ofs.write((char *)tmp.data(), nt * sizeof(float));
            tmp.resize(ny_w);
            for (int j = 0; j < ny_w; ++j) tmp[j] = (float)(g.yc[j + NG] / cfg.r2);
            ofs.write((char *)tmp.data(), ny_w * sizeof(float));
            tmp.resize(nx_a);
            for (int k = 0; k < nx_a; ++k) tmp[k] = (float)(g.xc[axis_i_list[k]] / cfg.r2);
            ofs.write((char *)tmp.data(), nx_a * sizeof(float));
            ofs.write((char *)wall_hist.data(), wall_hist.size() * sizeof(float));
            ofs.write((char *)axis_p_hist.data(), axis_p_hist.size() * sizeof(float));
            ofs.write((char *)axis_a_hist.data(), axis_a_hist.size() * sizeof(float));
        }

        // Write summary.json
        int jj_ctr = j_ctr - NG;
        double Iw_max = *std::max_element(Iw_r.begin(), Iw_r.end());
        double Ew_max = *std::max_element(Ew_r.begin(), Ew_r.end());
        double Ew_exc_max = *std::max_element(Ew_exc_r.begin(), Ew_exc_r.end());
        {
            std::ofstream ofs(cfg.out_dir + "/summary.json");
            ofs << std::setprecision(10);
            ofs << "{\n";
            ofs << "  \"mode\": \"" << cfg.mode << "\",\n";
            ofs << "  \"curtain_type\": \"" << cfg.curtain_type << "\",\n";
            ofs << "  \"nr\": " << cfg.nr << ",\n";
            ofs << "  \"nx\": " << g.nx << ", \"ny\": " << g.ny << ",\n";
            ofs << "  \"steps\": " << step << ",\n";
            ofs << "  \"wall_time_s\": " << elapsed << ",\n";
            ofs << "  \"ps_ratio\": " << cfg.ps_ratio << ",\n";
            ofs << "  \"ps_Pa\": " << ps << ",\n";
            ofs << "  \"p_ref_Pa\": " << p_ref << ",\n";
            ofs << "  \"rho_s\": " << rho_s << ",\n";
            ofs << "  \"u_s\": " << u_s << ",\n";
            ofs << "  \"u_sh\": " << u_sh << ",\n";
            ofs << "  \"c0\": " << c0 << ",\n";
            ofs << "  \"c_s\": " << c_s << ",\n";
            ofs << "  \"u_char\": " << u_char << ",\n";
            ofs << "  \"t_char\": " << t_char << ",\n";
            ofs << "  \"gamma_w\": " << cfg.gamma_w << ",\n";
            ofs << "  \"eta\": " << cfg.eta << ",\n";
            ofs << "  \"beta\": " << cfg.beta << ",\n";
            ofs << "  \"lambda_y\": " << cfg.lambda_y << ",\n";
            ofs << "  \"pulse_tau_nd\": " << cfg.pulse_tau_nd << ",\n";
            ofs << "  \"pw_max_center_Pa\": " << pw_max_center << ",\n";
            ofs << "  \"pw_max_global_Pa\": " << pw_max_global << ",\n";
            ofs << "  \"pw_max_center_ps\": " << pw_max_center / ps << ",\n";
            ofs << "  \"pw_max_global_ps\": " << pw_max_global / ps << ",\n";
            ofs << "  \"pw_max_r_nd\": " << pw_max_r / cfg.r2 << ",\n";
            ofs << "  \"pw_max_t_nd\": " << pw_max_t / t_char << ",\n";
            ofs << "  \"Iw_center\": " << Iw_r[jj_ctr] << ",\n";
            ofs << "  \"Iw_max\": " << Iw_max << ",\n";
            ofs << "  \"Iw_int\": " << Iw_int << ",\n";
            ofs << "  \"Ew_center\": " << Ew_r[jj_ctr] << ",\n";
            ofs << "  \"Ew_max\": " << Ew_max << ",\n";
            ofs << "  \"Ew_int\": " << Ew_int << ",\n";
            ofs << "  \"Ew_exc_center\": " << Ew_exc_r[jj_ctr] << ",\n";
            ofs << "  \"Ew_exc_max\": " << Ew_exc_max << ",\n";
            ofs << "  \"Ew_exc_int\": " << Ew_exc_int << ",\n";
            ofs << "  \"r_dam_nd\": " << r_dam << ",\n";
            ofs << "  \"V1_min_ratio\": " << (V1_0 > 0 ? V1_min / V1_0 : 0.0) << ",\n";
            ofs << "  \"V2_min_ratio\": " << V2_min / V2_0 << ",\n";
            ofs << "  \"t_c1_nd\": " << (cfg.eta > 1e-6 ? t_c1 / t_char : 0.0) << ",\n";
            ofs << "  \"t_c2_nd\": " << t_c2 / t_char << ",\n";
            ofs << "  \"ujet2_max_uc\": " << ujet2_max / u_char << ",\n";
            ofs << "  \"umax_axis_uc\": " << umax_axis_all / u_char << ",\n";
            ofs << "  \"contact_p_err\": " << contact_p_err << ",\n";
            ofs << "  \"shock_p_err\": " << shock_p_err << ",\n";
            ofs << "  \"num_ush\": " << num_ush << "\n";
            ofs << "}\n";
        }
        std::cout << "DONE [" << cfg.out_dir << "] " << g.nx << "x" << g.ny
                  << " steps=" << step << " wall_s=" << std::fixed << std::setprecision(2) << elapsed
                  << " pw_max/ps=" << std::setprecision(4) << pw_max_global / ps
                  << " (ctr=" << pw_max_center / ps << ")"
                  << " tc2*=" << t_c2 / t_char << " tc1*=" << t_c1 / t_char << "\n";
    }
};

static Config parse_args(int argc, char **argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--mode") c.mode = next();
        else if (a == "--curtain_type") c.curtain_type = next();
        else if (a == "--out_dir") c.out_dir = next();
        else if (a == "--nr") c.nr = std::stoi(next());
        else if (a == "--r2") c.r2 = std::stod(next());
        else if (a == "--ps_ratio") c.ps_ratio = std::stod(next());
        else if (a == "--gamma_w") c.gamma_w = std::stod(next());
        else if (a == "--eta") c.eta = std::stod(next());
        else if (a == "--beta") c.beta = std::stod(next());
        else if (a == "--lambda_y") c.lambda_y = std::stod(next());
        else if (a == "--t_end_nd") c.t_end_nd = std::stod(next());
        else if (a == "--cfl") c.cfl = std::stod(next());
        else if (a == "--pulse_tau_nd") c.pulse_tau_nd = std::stod(next());
        else if (a == "--shock_offset") c.shock_offset = std::stod(next());
        else if (a == "--far_extent") c.far_extent = std::stod(next());
        else if (a == "--n_snaps") c.n_snaps = std::stoi(next());
        else if (a == "--snap_times") c.snap_times = next();
        else if (a == "--dump_axis") c.dump_axis = true;
        else if (a == "--print_every") c.print_every = std::stoi(next());
        else { std::cerr << "Unknown arg: " << a << "\n"; std::exit(1); }
    }
    return c;
}

int main(int argc, char **argv) {
    Config cfg = parse_args(argc, argv);
    Solver s;
    s.cfg = cfg;
    s.setup();
    s.run();
    return 0;
}
