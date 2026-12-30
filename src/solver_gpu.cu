// FP64 CUDA GPU mirror of src/solver.cpp
// 5-equation quasi-conservative compressible multiphase Euler solver
// Allaire-Clerc-Kokh (2002) / Johnsen-Colonius (2006, 2009)
// Spatial: WENO5-Z (Borges et al. 2008) on primitive vars in uniform core,
//          MUSCL-minmod in stretched buffers and positivity-preserving fallback.
// Riemann: HLLC with exact contact-consistent volume-fraction advection.
// Temporal: 3rd-order SSP-RK3 (Shu-Osher).
// Geometry: s=1 axisymmetric (x, r); s=0 2D planar periodic in y (curtain).
// SoA layout: arr[m * N + id] for coalesced global memory access on RTX 3050.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << " : " << cudaGetErrorString(err) << "\n";             \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

static constexpr int NV = 6;
static constexpr int NG = 3;

static constexpr double GAMMA1 = 6.68;
static constexpr double PINFTY1 = 4.05e8;
static constexpr double RHO1_0 = 1000.0;

static constexpr double GAMMA2 = 1.4;
static constexpr double PINFTY2 = 0.0;
static constexpr double RHO2_0 = 1.2;

static constexpr double P0_AMB = 1.0e5;
static constexpr double EPS_A = 1.0e-6;
static constexpr double EPS_A_MIN = 1.0e-7;

static constexpr double INV_GM1_1 = 1.0 / (GAMMA1 - 1.0);
static double h_inv_gm1_2 = 1.0 / (GAMMA2 - 1.0);
__device__ __constant__ double d_inv_gm1_2;
static constexpr double GPI_1 = GAMMA1 * PINFTY1 / (GAMMA1 - 1.0);
static constexpr double GPI_2 = GAMMA2 * PINFTY2 / (GAMMA2 - 1.0);

struct Config {
    std::string mode = "axi";
    std::string curtain_type = "single";
    std::string out_dir = "out";
    int nr = 56;
    double r2 = 1.0e-3;
    double ps_ratio = 353.0;
    double gamma_w = 1.5;
    double gamma2 = 1.4;
    double eta = 0.0;
    double beta = 2.6;
    double lambda_y = 4.0;
    double t_end_nd = 6.0;
    double cfl = 0.30;
    double pulse_tau_nd = 0.0;
    double shock_offset = 1.0;
    double far_extent = 12.0;
    double stretch_q = 1.14;
    int n_snaps = 0;
    bool dump_axis = false;
    std::string snap_times = "";
    int print_every = 500;
};

struct Bubble {
    double xc, yc, R;
};

__host__ __device__ static inline double clamp_a(double a) {
    if (a < EPS_A_MIN) return EPS_A_MIN;
    if (a > 1.0 - EPS_A_MIN) return 1.0 - EPS_A_MIN;
    return a;
}

__host__ __device__ static inline void eos_mix(double a1, double &gm1, double &gamma, double &pinf) {
    a1 = clamp_a(a1);
    double a2 = 1.0 - a1;
#ifdef __CUDA_ARCH__
    double inv_gm1_2 = d_inv_gm1_2;
#else
    double inv_gm1_2 = h_inv_gm1_2;
#endif
    double inv_gm1 = a1 * INV_GM1_1 + a2 * inv_gm1_2;
    double gpi = a1 * GPI_1 + a2 * GPI_2;
    gm1 = 1.0 / inv_gm1;
    gamma = 1.0 + gm1;
    pinf = gpi * gm1 / gamma;
}

__host__ __device__ static inline void cons_to_prim_vals(
    double u0, double u1, double u2, double u3, double u4, double u5,
    double &ar1, double &ar2, double &u, double &v, double &p, double &a1, double &c_out) {
    a1 = clamp_a(u5);
    ar1 = (u0 > 1e-12) ? u0 : 1e-12;
    ar2 = (u1 > 1e-12) ? u1 : 1e-12;
    double rho = ar1 + ar2;
    u = u2 / rho;
    v = u3 / rho;
    double gm1, gamma, pinf;
    eos_mix(a1, gm1, gamma, pinf);
    double ke = 0.5 * rho * (u * u + v * v);
    p = gm1 * (u4 - ke) - gamma * pinf;
    if (p + pinf < 1.0) p = -pinf + 1.0;
    double val = gamma * (p + pinf) / rho;
    c_out = sqrt(val > 1.0 ? val : 1.0);
}

__host__ __device__ static inline void prim_to_cons_vals(
    double ar1, double ar2, double u, double v, double p, double a1_in,
    double &u0, double &u1, double &u2, double &u3, double &u4, double &u5) {
    double a1 = clamp_a(a1_in);
    double rho = ar1 + ar2;
    double gm1, gamma, pinf;
    eos_mix(a1, gm1, gamma, pinf);
    u0 = ar1;
    u1 = ar2;
    u2 = rho * u;
    u3 = rho * v;
    u4 = (p + gamma * pinf) / gm1 + 0.5 * rho * (u * u + v * v);
    u5 = a1;
}

__device__ static inline bool valid_prim_d(const double W[NV]) {
    if (!isfinite(W[0]) || !isfinite(W[1]) || !isfinite(W[2]) ||
        !isfinite(W[3]) || !isfinite(W[4]) || !isfinite(W[5]))
        return false;
    if (W[5] < EPS_A || W[5] > 1.0 - EPS_A) return false;
    if (W[0] <= 1e-12 || W[1] <= 1e-12) return false;
    double gm1, gamma, pinf;
    eos_mix(W[5], gm1, gamma, pinf);
    if (W[4] + pinf <= 10.0) return false;
    return true;
}

__device__ static inline double weno5z_d(double f0, double f1, double f2, double f3, double f4) {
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

    const double tau5 = fabs(b0 - b2);
    const double eps = 1.0e-40;
    const double r0 = tau5 / (b0 + eps);
    const double r1 = tau5 / (b1 + eps);
    const double r2 = tau5 / (b2 + eps);

    const double a0 = 0.1 * (1.0 + r0 * r0);
    const double a1 = 0.6 * (1.0 + r1 * r1);
    const double a2 = 0.3 * (1.0 + r2 * r2);
    return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2);
}

__device__ static inline double minmod_d(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (fabs(a) < fabs(b)) ? a : b;
}

__device__ static inline double muscl_left_d(double fm, double f0, double fp, double dxm, double dx0, double dxp) {
    double sL = (f0 - fm) / (0.5 * (dxm + dx0));
    double sR = (fp - f0) / (0.5 * (dx0 + dxp));
    return f0 + 0.5 * dx0 * minmod_d(sL, sR);
}

__device__ static inline double muscl_right_d(double fm, double f0, double fp, double dxm, double dx0, double dxp) {
    double sL = (f0 - fm) / (0.5 * (dxm + dx0));
    double sR = (fp - f0) / (0.5 * (dx0 + dxp));
    return f0 - 0.5 * dx0 * minmod_d(sL, sR);
}

__device__ static inline void hllc_flux_d(
    const double WL[NV], const double WR[NV], int dir,
    double F[5], double &u_face, double &F_alpha) {
    double a1L = clamp_a(WL[5]), a1R = clamp_a(WR[5]);
    double rhoL = WL[0] + WL[1], rhoR = WR[0] + WR[1];
    double gm1L, gL, piL, gm1R, gR, piR;
    eos_mix(a1L, gm1L, gL, piL);
    eos_mix(a1R, gm1R, gR, piR);
    double pL = WL[4], pR = WR[4];
    double cL = sqrt(fmax(gL * (pL + piL) / fmax(rhoL, 1e-12), 1.0));
    double cR = sqrt(fmax(gR * (pR + piR) / fmax(rhoR, 1e-12), 1.0));

    double qnL = (dir == 0) ? WL[2] : WL[3];
    double qtL = (dir == 0) ? WL[3] : WL[2];
    double qnR = (dir == 0) ? WR[2] : WR[3];
    double qtR = (dir == 0) ? WR[3] : WR[2];

    double srhoL = sqrt(fmax(rhoL, 1e-12)), srhoR = sqrt(fmax(rhoR, 1e-12));
    double inv_sr = 1.0 / (srhoL + srhoR);
    double qn_roe = (srhoL * qnL + srhoR * qnR) * inv_sr;
    double c2_roe = (srhoL * cL * cL + srhoR * cR * cR) * inv_sr
                    + 0.5 * (srhoL * srhoR) * inv_sr * inv_sr * (qnR - qnL) * (qnR - qnL);
    double c_roe = sqrt(fmax(c2_roe, 1.0));
    double SL = fmin(qnL - cL, qn_roe - c_roe);
    double SR = fmax(qnR + cR, qn_roe + c_roe);

    double dL = rhoL * (SL - qnL);
    double dR = rhoR * (SR - qnR);
    double denom = dL - dR;
    double Sstar = (fabs(denom) < 1e-12) ? (0.5 * (qnL + qnR))
                                         : ((pR - pL + qnL * dL - qnR * dR) / denom);

    if (SL >= 0.0) {
        double E = (pL + gL * piL) / gm1L + 0.5 * rhoL * (qnL * qnL + qtL * qtL);
        F[0] = WL[0] * qnL;
        F[1] = WL[1] * qnL;
        F[2] = (dir == 0) ? (rhoL * qnL * qnL + pL) : (rhoL * qnL * qtL);
        F[3] = (dir == 0) ? (rhoL * qnL * qtL) : (rhoL * qnL * qnL + pL);
        F[4] = (E + pL) * qnL;
        u_face = qnL;
        F_alpha = a1L * u_face;
    } else if (SR <= 0.0) {
        double E = (pR + gR * piR) / gm1R + 0.5 * rhoR * (qnR * qnR + qtR * qtR);
        F[0] = WR[0] * qnR;
        F[1] = WR[1] * qnR;
        F[2] = (dir == 0) ? (rhoR * qnR * qnR + pR) : (rhoR * qnR * qtR);
        F[3] = (dir == 0) ? (rhoR * qnR * qtR) : (rhoR * qnR * qnR + pR);
        F[4] = (E + pR) * qnR;
        u_face = qnR;
        F_alpha = a1R * u_face;
    } else if (Sstar >= 0.0) {
        double E = (pL + gL * piL) / gm1L + 0.5 * rhoL * (qnL * qnL + qtL * qtL);
        double UL0 = WL[0], UL1 = WL[1];
        double UL2 = rhoL * WL[2], UL3 = rhoL * WL[3];
        double FL0 = WL[0] * qnL, FL1 = WL[1] * qnL;
        double FL2 = (dir == 0) ? (rhoL * qnL * qnL + pL) : (rhoL * qnL * qtL);
        double FL3 = (dir == 0) ? (rhoL * qnL * qtL) : (rhoL * qnL * qnL + pL);
        double FL4 = (E + pL) * qnL;
        double sd = SL - Sstar;
        double fac = (fabs(sd) > 1e-12) ? ((SL - qnL) / sd) : 1.0;
        double Us0 = fac * UL0, Us1 = fac * UL1;
        double Us2 = (dir == 0) ? (fac * rhoL * Sstar) : (fac * rhoL * qtL);
        double Us3 = (dir == 0) ? (fac * rhoL * qtL) : (fac * rhoL * Sstar);
        double dk = SL - qnL;
        double pk = (fabs(dk) > 1e-12) ? (pL / dk) : 0.0;
        double Us4 = fac * (E + (Sstar - qnL) * (rhoL * Sstar + pk));
        F[0] = FL0 + SL * (Us0 - UL0);
        F[1] = FL1 + SL * (Us1 - UL1);
        F[2] = FL2 + SL * (Us2 - UL2);
        F[3] = FL3 + SL * (Us3 - UL3);
        F[4] = FL4 + SL * (Us4 - E);
        u_face = Sstar;
        F_alpha = a1L * u_face;
    } else {
        double E = (pR + gR * piR) / gm1R + 0.5 * rhoR * (qnR * qnR + qtR * qtR);
        double UR0 = WR[0], UR1 = WR[1];
        double UR2 = rhoR * WR[2], UR3 = rhoR * WR[3];
        double FR0 = WR[0] * qnR, FR1 = WR[1] * qnR;
        double FR2 = (dir == 0) ? (rhoR * qnR * qnR + pR) : (rhoR * qnR * qtR);
        double FR3 = (dir == 0) ? (rhoR * qnR * qtR) : (rhoR * qnR * qnR + pR);
        double FR4 = (E + pR) * qnR;
        double sd = SR - Sstar;
        double fac = (fabs(sd) > 1e-12) ? ((SR - qnR) / sd) : 1.0;
        double Us0 = fac * UR0, Us1 = fac * UR1;
        double Us2 = (dir == 0) ? (fac * rhoR * Sstar) : (fac * rhoR * qtR);
        double Us3 = (dir == 0) ? (fac * rhoR * qtR) : (fac * rhoR * Sstar);
        double dk = SR - qnR;
        double pk = (fabs(dk) > 1e-12) ? (pR / dk) : 0.0;
        double Us4 = fac * (E + (Sstar - qnR) * (rhoR * Sstar + pk));
        F[0] = FR0 + SR * (Us0 - UR0);
        F[1] = FR1 + SR * (Us1 - UR1);
        F[2] = FR2 + SR * (Us2 - UR2);
        F[3] = FR3 + SR * (Us3 - UR3);
        F[4] = FR4 + SR * (Us4 - E);
        u_face = Sstar;
        F_alpha = a1R * u_face;
    }
}

// =====================================================================
// CUDA Kernels
// =====================================================================

__constant__ double d_inflow_U[NV];

__global__ void k_apply_bc_x(double *U, int nx, int ny, int nxt, int nyt, int mode_id) {
    int j = blockIdx.x * blockDim.x + threadIdx.x + NG;
    if (j >= ny + NG) return;
    size_t N = (size_t)nxt * nyt;
    for (int k = 0; k < NG; ++k) {
        size_t gl = (size_t)j * nxt + k;
        size_t gr = (size_t)j * nxt + (nx + NG + k);
        if (mode_id == 0) { // 1d_contact periodic
            size_t sl = (size_t)j * nxt + (nx + k);
            size_t sr = (size_t)j * nxt + (NG + k);
            for (int m = 0; m < NV; ++m) {
                U[m * N + gl] = U[m * N + sl];
                U[m * N + gr] = U[m * N + sr];
            }
        } else if (mode_id == 2) { // rayleigh outflow
            size_t sl = (size_t)j * nxt + NG;
            size_t sr = (size_t)j * nxt + (nx + NG - 1);
            for (int m = 0; m < NV; ++m) {
                U[m * N + gl] = U[m * N + sl];
                U[m * N + gr] = U[m * N + sr];
            }
        } else { // left inflow, right rigid wall
            size_t sr = (size_t)j * nxt + (nx + NG - 1 - k);
            for (int m = 0; m < NV; ++m) {
                U[m * N + gl] = d_inflow_U[m];
                double val = U[m * N + sr];
                U[m * N + gr] = (m == 2) ? -val : val;
            }
        }
    }
}

__global__ void k_apply_bc_y(double *U, int nx, int ny, int nxt, int nyt, int geom_s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nxt) return;
    size_t N = (size_t)nxt * nyt;
    for (int k = 0; k < NG; ++k) {
        size_t gb = (size_t)k * nxt + i;
        size_t gt = (size_t)(ny + NG + k) * nxt + i;
        if (geom_s == 1) {
            size_t sb = (size_t)(NG + (NG - 1 - k)) * nxt + i;
            size_t st = (size_t)(ny + NG - 1) * nxt + i;
            for (int m = 0; m < NV; ++m) {
                double val = U[m * N + sb];
                U[m * N + gb] = (m == 3) ? -val : val;
                U[m * N + gt] = U[m * N + st];
            }
        } else {
            size_t sb = (size_t)(ny + k) * nxt + i;
            size_t st = (size_t)(NG + k) * nxt + i;
            for (int m = 0; m < NV; ++m) {
                U[m * N + gb] = U[m * N + sb];
                U[m * N + gt] = U[m * N + st];
            }
        }
    }
}

__global__ void k_cons_to_prim_rate(
    const double *__restrict__ U, double *__restrict__ W,
    const double *__restrict__ dx, const double *__restrict__ dy,
    int nx, int ny, int nxt, int nyt, bool calc_rate, double *max_rate_blk) {
    size_t N = (size_t)nxt * nyt;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    double loc_rate = 0.0;
    if (i < nxt && j < nyt) {
        size_t id = (size_t)j * nxt + i;
        double ar1, ar2, u, v, p, a1, c;
        cons_to_prim_vals(U[0 * N + id], U[1 * N + id], U[2 * N + id],
                          U[3 * N + id], U[4 * N + id], U[5 * N + id],
                          ar1, ar2, u, v, p, a1, c);
        W[0 * N + id] = ar1;
        W[1 * N + id] = ar2;
        W[2 * N + id] = u;
        W[3 * N + id] = v;
        W[4 * N + id] = p;
        W[5 * N + id] = a1;
        if (calc_rate && i >= NG && i < nx + NG && j >= NG && j < ny + NG) {
            loc_rate = (fabs(u) + c) / dx[i] + ((ny > 1) ? (fabs(v) + c) / dy[j] : 0.0);
        }
    }
    if (calc_rate) {
        __shared__ double sdata[256];
        int tid = threadIdx.y * blockDim.x + threadIdx.x;
        sdata[tid] = loc_rate;
        __syncthreads();
        for (int s = (blockDim.x * blockDim.y) / 2; s > 0; s >>= 1) {
            if (tid < s) sdata[tid] = fmax(sdata[tid], sdata[tid + s]);
            __syncthreads();
        }
        if (tid == 0) {
            int bid = blockIdx.y * gridDim.x + blockIdx.x;
            max_rate_blk[bid] = sdata[0];
        }
    }
}

__global__ void k_flux_x(
    const double *__restrict__ W, const double *__restrict__ dx,
    const uint8_t *__restrict__ unif_x,
    double *__restrict__ fx, double *__restrict__ ufx, double *__restrict__ fax,
    int nx, int ny, int nxt, int nyt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + (NG - 1);
    int j = blockIdx.y * blockDim.y + threadIdx.y + NG;
    if (i >= nx + NG || j >= ny + NG) return;
    size_t N = (size_t)nxt * nyt;
    size_t row = (size_t)j * nxt;
    double WL[NV], WR[NV];

    bool use_wL = (unif_x[i] != 0);
    if (use_wL) {
        const double *Wa = W + 5 * N + row;
        const double *Wp = W + 4 * N + row;
        double a_min = Wa[i - 2], a_max = Wa[i - 2];
        double p_min = Wp[i - 2], p_max = Wp[i - 2];
        for (int k = -1; k <= 2; ++k) {
            a_min = fmin(a_min, Wa[i + k]); a_max = fmax(a_max, Wa[i + k]);
            p_min = fmin(p_min, Wp[i + k]); p_max = fmax(p_max, Wp[i + k]);
        }
        if ((a_max - a_min > 0.05) && (p_max > 8.0 * fmax(p_min, 1.0e4))) use_wL = false;
    }
    if (use_wL) {
        for (int m = 0; m < NV; ++m) {
            const double *Wm = W + m * N + row;
            WL[m] = weno5z_d(Wm[i - 2], Wm[i - 1], Wm[i], Wm[i + 1], Wm[i + 2]);
        }
        if (!valid_prim_d(WL)) use_wL = false;
    }
    if (!use_wL) {
        for (int m = 0; m < NV; ++m) {
            const double *Wm = W + m * N + row;
            WL[m] = muscl_left_d(Wm[i - 1], Wm[i], Wm[i + 1], dx[i - 1], dx[i], dx[i + 1]);
        }
        if (!valid_prim_d(WL)) {
            for (int m = 0; m < NV; ++m) WL[m] = W[m * N + row + i];
        }
    }

    bool use_wR = (unif_x[i + 1] != 0);
    if (use_wR) {
        const double *Wa = W + 5 * N + row;
        const double *Wp = W + 4 * N + row;
        double a_min = Wa[i - 1], a_max = Wa[i - 1];
        double p_min = Wp[i - 1], p_max = Wp[i - 1];
        for (int k = 0; k <= 3; ++k) {
            a_min = fmin(a_min, Wa[i + k]); a_max = fmax(a_max, Wa[i + k]);
            p_min = fmin(p_min, Wp[i + k]); p_max = fmax(p_max, Wp[i + k]);
        }
        if ((a_max - a_min > 0.05) && (p_max > 8.0 * fmax(p_min, 1.0e4))) use_wR = false;
    }
    if (use_wR) {
        for (int m = 0; m < NV; ++m) {
            const double *Wm = W + m * N + row;
            WR[m] = weno5z_d(Wm[i + 3], Wm[i + 2], Wm[i + 1], Wm[i], Wm[i - 1]);
        }
        if (!valid_prim_d(WR)) use_wR = false;
    }
    if (!use_wR) {
        for (int m = 0; m < NV; ++m) {
            const double *Wm = W + m * N + row;
            WR[m] = muscl_right_d(Wm[i], Wm[i + 1], Wm[i + 2], dx[i], dx[i + 1], dx[i + 2]);
        }
        if (!valid_prim_d(WR)) {
            for (int m = 0; m < NV; ++m) WR[m] = W[m * N + row + i + 1];
        }
    }

    double F[5], uf, fa;
    hllc_flux_d(WL, WR, 0, F, uf, fa);
    size_t id = row + i;
    for (int m = 0; m < 5; ++m) fx[m * N + id] = F[m];
    ufx[id] = uf;
    fax[id] = fa;
}

__global__ void k_flux_y(
    const double *__restrict__ W, const double *__restrict__ dy,
    const uint8_t *__restrict__ unif_y,
    double *__restrict__ fy, double *__restrict__ ufy, double *__restrict__ fay,
    int nx, int ny, int nxt, int nyt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + NG;
    int j = blockIdx.y * blockDim.y + threadIdx.y + (NG - 1);
    if (i >= nx + NG || j >= ny + NG) return;
    size_t N = (size_t)nxt * nyt;
    double WL[NV], WR[NV];

    bool use_wL = (unif_y[j] != 0);
    if (use_wL) {
        const double *Wa = W + 5 * N + i;
        const double *Wp = W + 4 * N + i;
        double a_min = Wa[(j - 2) * nxt], a_max = Wa[(j - 2) * nxt];
        double p_min = Wp[(j - 2) * nxt], p_max = Wp[(j - 2) * nxt];
        for (int k = -1; k <= 2; ++k) {
            a_min = fmin(a_min, Wa[(j + k) * nxt]); a_max = fmax(a_max, Wa[(j + k) * nxt]);
            p_min = fmin(p_min, Wp[(j + k) * nxt]); p_max = fmax(p_max, Wp[(j + k) * nxt]);
        }
        if ((a_max - a_min > 0.05) && (p_max > 8.0 * fmax(p_min, 1.0e4))) use_wL = false;
    }
    if (use_wL) {
        for (int m = 0; m < NV; ++m) {
            const double *Wm = W + m * N + i;
            WL[m] = weno5z_d(Wm[(j - 2) * nxt], Wm[(j - 1) * nxt], Wm[j * nxt],
                             Wm[(j + 1) * nxt], Wm[(j + 2) * nxt]);
        }
        if (!valid_prim_d(WL)) use_wL = false;
    }
    if (!use_wL) {
        for (int m = 0; m < NV; ++m) {
            const double *Wm = W + m * N + i;
            WL[m] = muscl_left_d(Wm[(j - 1) * nxt], Wm[j * nxt], Wm[(j + 1) * nxt],
                                 dy[j - 1], dy[j], dy[j + 1]);
        }
        if (!valid_prim_d(WL)) {
            for (int m = 0; m < NV; ++m) WL[m] = W[m * N + (size_t)j * nxt + i];
        }
    }

    bool use_wR = (unif_y[j + 1] != 0);
    if (use_wR) {
        const double *Wa = W + 5 * N + i;
        const double *Wp = W + 4 * N + i;
        double a_min = Wa[(j - 1) * nxt], a_max = Wa[(j - 1) * nxt];
        double p_min = Wp[(j - 1) * nxt], p_max = Wp[(j - 1) * nxt];
        for (int k = 0; k <= 3; ++k) {
            a_min = fmin(a_min, Wa[(j + k) * nxt]); a_max = fmax(a_max, Wa[(j + k) * nxt]);
            p_min = fmin(p_min, Wp[(j + k) * nxt]); p_max = fmax(p_max, Wp[(j + k) * nxt]);
        }
        if ((a_max - a_min > 0.05) && (p_max > 8.0 * fmax(p_min, 1.0e4))) use_wR = false;
    }
    if (use_wR) {
        for (int m = 0; m < NV; ++m) {
            const double *Wm = W + m * N + i;
            WR[m] = weno5z_d(Wm[(j + 3) * nxt], Wm[(j + 2) * nxt], Wm[(j + 1) * nxt],
                             Wm[j * nxt], Wm[(j - 1) * nxt]);
        }
        if (!valid_prim_d(WR)) use_wR = false;
    }
    if (!use_wR) {
        for (int m = 0; m < NV; ++m) {
            const double *Wm = W + m * N + i;
            WR[m] = muscl_right_d(Wm[j * nxt], Wm[(j + 1) * nxt], Wm[(j + 2) * nxt],
                                  dy[j], dy[j + 1], dy[j + 2]);
        }
        if (!valid_prim_d(WR)) {
            for (int m = 0; m < NV; ++m) WR[m] = W[m * N + (size_t)(j + 1) * nxt + i];
        }
    }

    double F[5], uf, fa;
    hllc_flux_d(WL, WR, 1, F, uf, fa);
    size_t id = (size_t)j * nxt + i;
    for (int m = 0; m < 5; ++m) fy[m * N + id] = F[m];
    ufy[id] = uf;
    fay[id] = fa;
}

__global__ void k_rk_update(
    double *__restrict__ Udst, const double *__restrict__ U0, const double *__restrict__ Ucur,
    const double *__restrict__ W,
    const double *__restrict__ fx, const double *__restrict__ fy,
    const double *__restrict__ ufx, const double *__restrict__ ufy,
    const double *__restrict__ fax, const double *__restrict__ fay,
    const double *__restrict__ dx, const double *__restrict__ dy, const double *__restrict__ yc,
    int nx, int ny, int nxt, int nyt, int geom_s,
    double c0_w, double c1_w, double dt_w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + NG;
    int j = blockIdx.y * blockDim.y + threadIdx.y + NG;
    if (i >= nx + NG || j >= ny + NG) return;
    size_t N = (size_t)nxt * nyt;
    size_t id = (size_t)j * nxt + i;
    size_t il = id - 1;
    double inv_dx = 1.0 / dx[i];
    double inv_dy = 1.0 / dy[j];
    double a1c = clamp_a(Ucur[5 * N + id]);

    double rhs[NV];
    for (int m = 0; m < 5; ++m) {
        rhs[m] = -(fx[m * N + id] - fx[m * N + il]) * inv_dx;
    }
    rhs[5] = -(fax[id] - fax[il]) * inv_dx + a1c * (ufx[id] - ufx[il]) * inv_dx;

    if (ny > 1) {
        size_t jd = id - nxt;
        if (geom_s == 1) {
            // Exact conservative cylindrical finite-volume radial divergence
            // r_lo = 0 identically at symmetry axis j = NG (zero 1/r source overshoot!)
            double rj = yc[j];
            double r_lo = rj - 0.5 * dy[j];
            double r_hi = rj + 0.5 * dy[j];
            double inv_rdy = 1.0 / (rj * dy[j]);
            for (int m = 0; m < 5; ++m) {
                rhs[m] -= (r_hi * fy[m * N + id] - r_lo * fy[m * N + jd]) * inv_rdy;
            }
            rhs[3] += W[4 * N + id] / rj; // pressure contribution to radial momentum
        } else {
            for (int m = 0; m < 5; ++m) {
                rhs[m] -= (fy[m * N + id] - fy[m * N + jd]) * inv_dy;
            }
        }
        rhs[5] += -(fay[id] - fay[jd]) * inv_dy + a1c * (ufy[id] - ufy[jd]) * inv_dy;
    }

    double un[NV];
    for (int m = 0; m < NV; ++m) {
        un[m] = c0_w * U0[m * N + id] + c1_w * Ucur[m * N + id] + dt_w * rhs[m];
    }
    if (un[5] < EPS_A_MIN) un[5] = EPS_A_MIN;
    if (un[5] > 1.0 - EPS_A_MIN) un[5] = 1.0 - EPS_A_MIN;
    if (un[0] < 1.0e-12) un[0] = 1.0e-12;
    if (un[1] < 1.0e-12) un[1] = 1.0e-12;
    for (int m = 0; m < NV; ++m) Udst[m * N + id] = un[m];
}

__global__ void k_extract_wall_p(const double *__restrict__ U, double *__restrict__ pw_out,
                                 int wall_i, int ny, int nxt, int nyt) {
    int jj = blockIdx.x * blockDim.x + threadIdx.x;
    if (jj >= ny) return;
    size_t N = (size_t)nxt * nyt;
    size_t id = (size_t)(jj + NG) * nxt + wall_i;
    double ar1, ar2, u, v, p, a1, c;
    cons_to_prim_vals(U[0 * N + id], U[1 * N + id], U[2 * N + id],
                      U[3 * N + id], U[4 * N + id], U[5 * N + id],
                      ar1, ar2, u, v, p, a1, c);
    pw_out[jj] = p;
}

// =====================================================================
// Host setup & driver (identical to solver.cpp)
// =====================================================================

static void compute_rh_liquid(double ps, double p0, double &rho_s, double &u_s, double &u_sh,
                              double &c0, double &c_s, double &p_ref) {
    c0 = std::sqrt(GAMMA1 * (p0 + PINFTY1) / RHO1_0);
    double Pis = (ps + PINFTY1) / (p0 + PINFTY1);
    rho_s = RHO1_0 * ((GAMMA1 + 1.0) * Pis + (GAMMA1 - 1.0)) / ((GAMMA1 - 1.0) * Pis + (GAMMA1 + 1.0));
    u_sh = c0 * std::sqrt(0.5 * (GAMMA1 + 1.0) / GAMMA1 * (Pis - 1.0) + 1.0);
    u_s = (ps - p0) / (RHO1_0 * u_sh);
    c_s = std::sqrt(GAMMA1 * (ps + PINFTY1) / rho_s);
    double pr = ps + rho_s * c_s * u_s;
    for (int it = 0; it < 40; ++it) {
        double Pi = (pr + PINFTY1) / (ps + PINFTY1);
        double coef = 0.5 * (GAMMA1 + 1.0) / GAMMA1;
        double rad = coef * (Pi - 1.0) + 1.0;
        double ush_r = c_s * std::sqrt(rad);
        double dush_dp = c_s * 0.5 / std::sqrt(rad) * coef / (ps + PINFTY1);
        double f = (pr - ps) / (rho_s * ush_r) - u_s;
        double df = (ush_r - (pr - ps) * dush_dp) / (rho_s * ush_r * ush_r);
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
        if (path[i] == '/' || i + 1 == path.size()) mkdir(cur.c_str(), 0755);
    }
}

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
            if (d < 0.25 * h && !buf.empty()) { buf.back() += d; break; }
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
            if (d < 0.25 * h_adj) { widths.back() += d; break; }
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
        for (int k = -2; k <= 2; ++k)
            if (std::abs(dx[i + k] - ref) > 1e-9 * ref) ok = false;
        unif[i] = ok ? 1 : 0;
    }
}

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
        else if (a == "--gamma2") c.gamma2 = std::stod(next());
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

static void write_snapshot_host(const std::string &path, const std::vector<double> &U,
                                int nx, int ny, int nxt, int nyt, double t_nd,
                                const std::vector<double> &dx, const std::vector<double> &dy,
                                const std::vector<double> &xc, const std::vector<double> &yc,
                                double r2, double ps, double u_char) {
    size_t N = (size_t)nxt * nyt;
    std::vector<double> rho_all(N, RHO1_0), p_all(N, P0_AMB), a2_all(N, EPS_A), u_all(N, 0.0), v_all(N, 0.0);
    for (int j = 0; j < nyt; ++j) {
        for (int i = 0; i < nxt; ++i) {
            size_t id = (size_t)j * nxt + i;
            double ar1, ar2, u, v, p, a1, c;
            cons_to_prim_vals(U[0 * N + id], U[1 * N + id], U[2 * N + id],
                              U[3 * N + id], U[4 * N + id], U[5 * N + id],
                              ar1, ar2, u, v, p, a1, c);
            rho_all[id] = ar1 + ar2;
            p_all[id] = p;
            a2_all[id] = 1.0 - a1;
            u_all[id] = u;
            v_all[id] = v;
        }
    }
    std::ofstream ofs(path, std::ios::binary);
    int32_t nx32 = nx, ny32 = ny;
    ofs.write((char *)&nx32, 4);
    ofs.write((char *)&ny32, 4);
    ofs.write((char *)&t_nd, 8);
    std::vector<float> buf(nx);
    for (int i = NG; i < nx + NG; ++i) buf[i - NG] = (float)(xc[i] / r2);
    ofs.write((char *)buf.data(), nx * sizeof(float));
    buf.resize(ny);
    for (int j = NG; j < ny + NG; ++j) buf[j - NG] = (float)(yc[j] / r2);
    ofs.write((char *)buf.data(), ny * sizeof(float));

    size_t stride = (size_t)nx * ny;
    std::vector<float> fld(stride * 6);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int ii = i + NG, jj = j + NG;
            size_t id = (size_t)jj * nxt + ii;
            size_t oi = (size_t)j * nx + i;
            double rho = rho_all[id];
            double drdx = (rho_all[id + 1] - rho_all[id - 1]) / (dx[ii] + 0.5 * (dx[ii + 1] + dx[ii - 1]));
            double drdy = (ny > 1) ? (rho_all[id + nxt] - rho_all[id - nxt]) / (dy[jj] + 0.5 * (dy[jj + 1] + dy[jj - 1])) : 0.0;
            double sch = std::hypot(drdx, drdy) / std::max(rho, 1e-6);
            fld[0 * stride + oi] = (float)(p_all[id] / ps);
            fld[1 * stride + oi] = (float)(rho / RHO1_0);
            fld[2 * stride + oi] = (float)(sch * r2);
            fld[3 * stride + oi] = (float)(a2_all[id]);
            fld[4 * stride + oi] = (float)(u_all[id] / u_char);
            fld[5 * stride + oi] = (float)(v_all[id] / u_char);
        }
    }
    ofs.write((char *)fld.data(), fld.size() * sizeof(float));
}

int main(int argc, char **argv) {
    Config cfg = parse_args(argc, argv);
    h_inv_gm1_2 = 1.0 / (cfg.gamma2 - 1.0);
    CUDA_CHECK(cudaMemcpyToSymbol(d_inv_gm1_2, &h_inv_gm1_2, sizeof(double)));
    double ps = cfg.ps_ratio * P0_AMB;
    double rho_s, u_s, u_sh, c0, c_s, p_ref;
    compute_rh_liquid(ps, P0_AMB, rho_s, u_s, u_sh, c0, c_s, p_ref);
    double u_char = std::sqrt(ps / RHO1_0);
    double t_char = cfg.r2 * std::sqrt(RHO1_0 / ps);

    double inflow_U[NV];
    prim_to_cons_vals((1.0 - EPS_A) * rho_s, EPS_A * RHO2_0, u_s, 0.0, ps, 1.0 - EPS_A,
                      inflow_U[0], inflow_U[1], inflow_U[2], inflow_U[3], inflow_U[4], inflow_U[5]);

    double h = cfg.r2 / cfg.nr;
    int nx = 0, ny = 0, geom_s = 1, mode_id = 3;
    std::vector<double> dx, dy, xc, yc;
    std::vector<uint8_t> unif_x, unif_y;
    std::vector<Bubble> bubbles;
    double x_shock0 = 0.0;

    if (cfg.mode == "1d_contact") {
        geom_s = 0; mode_id = 0;
        build_1d_axis(-2.0 * cfg.r2, 2.0 * cfg.r2, -2.0 * cfg.r2, 2.0 * cfg.r2,
                      4.0 * cfg.r2 / cfg.nr, 1.0, false, false, dx, xc, unif_x, nx);
        ny = 1; dy.assign(1 + 2 * NG, dx[NG]); yc.assign(1 + 2 * NG, 0.0); unif_y.assign(1 + 2 * NG, 1);
    } else if (cfg.mode == "1d_shock") {
        geom_s = 0; mode_id = 1;
        build_1d_axis(-8.0 * cfg.r2, 0.0, -8.0 * cfg.r2, 0.0, h, 1.0, false, false, dx, xc, unif_x, nx);
        ny = 1; dy.assign(1 + 2 * NG, h); yc.assign(1 + 2 * NG, 0.0); unif_y.assign(1 + 2 * NG, 1);
        x_shock0 = -4.0 * cfg.r2;
    } else if (cfg.mode == "rayleigh") {
        geom_s = 1; mode_id = 2;
        double fine = 1.6 * cfg.r2;
        double far = std::max(cfg.far_extent, 12.0) * cfg.r2;
        build_1d_axis(-far, far, -fine, fine, h, cfg.stretch_q, true, true, dx, xc, unif_x, nx);
        build_1d_axis(0.0, far, 0.0, fine, h, cfg.stretch_q, false, true, dy, yc, unif_y, ny);
        bubbles.push_back({0.0, 0.0, cfg.r2});
    } else if (cfg.mode == "axi") {
        geom_s = 1; mode_id = 3;
        double R2 = cfg.r2, R1 = cfg.eta * R2, x2 = -cfg.gamma_w * R2;
        bubbles.push_back({x2, 0.0, R2});
        double left_edge = x2 - R2, max_R = R2;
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
        build_1d_axis(far_x, 0.0, fine_x_lo, 0.0, h, cfg.stretch_q, true, false, dx, xc, unif_x, nx);
        build_1d_axis(0.0, far_r, 0.0, fine_r_hi, h, cfg.stretch_q, false, true, dy, yc, unif_y, ny);
    } else if (cfg.mode == "curtain") {
        geom_s = 0; mode_id = 3;
        double R2 = cfg.r2, R1 = cfg.eta * R2, Sy = cfg.lambda_y * R2;
        double x2 = -cfg.gamma_w * R2, x1 = x2 - cfg.beta * R2, x0 = x1 - cfg.beta * R2;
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
            return 1;
        }
        double left_edge = x2 - R2;
        for (const auto &b : bubbles) left_edge = std::min(left_edge, b.xc - b.R);
        x_shock0 = left_edge - cfg.shock_offset * R2;
        double fine_x_lo = x_shock0 - 0.5 * R2;
        double far_x = std::min(fine_x_lo - cfg.far_extent * R2, -20.0 * R2);
        build_1d_axis(far_x, 0.0, fine_x_lo, 0.0, h, cfg.stretch_q, true, false, dx, xc, unif_x, nx);
        build_1d_axis(-0.5 * Sy, 0.5 * Sy, -0.5 * Sy, 0.5 * Sy, h, 1.0, false, false, dy, yc, unif_y, ny);
    }

    int nxt = nx + 2 * NG, nyt = ny + 2 * NG;
    size_t N = (size_t)nxt * nyt;
    std::vector<double> hU(N * NV, 0.0);
    double delta = 1.5 * h;
    for (int j = NG; j < ny + NG; ++j) {
        for (int i = NG; i < nx + NG; ++i) {
            size_t id = (size_t)j * nxt + i;
            double x = xc[i], y = yc[j];
            double ar1, ar2, u, v, p, a1;
            if (cfg.mode == "1d_contact") {
                double d = std::abs(x) - 0.5 * cfg.r2;
                double a2 = EPS_A + (1.0 - 2.0 * EPS_A) * 0.5 * (1.0 - std::tanh(d / (0.04 * cfg.r2)));
                a1 = 1.0 - a2; ar1 = a1 * RHO1_0; ar2 = a2 * RHO2_0; u = 100.0; v = 0.0; p = P0_AMB;
            } else if (cfg.mode == "1d_shock") {
                double sh = 0.5 * (1.0 - std::tanh((x - x_shock0) / h));
                a1 = 1.0 - EPS_A;
                double rho_l = RHO1_0 + sh * (rho_s - RHO1_0);
                ar1 = a1 * rho_l; ar2 = EPS_A * RHO2_0;
                u = sh * u_s; v = 0.0; p = P0_AMB + sh * (ps - P0_AMB);
            } else if (cfg.mode == "rayleigh") {
                double rad = std::hypot(x, y);
                double d = rad - cfg.r2;
                double a2 = EPS_A + (1.0 - 2.0 * EPS_A) * 0.5 * (1.0 - std::tanh(d / delta));
                a1 = 1.0 - a2;
                p = (rad <= cfg.r2) ? P0_AMB : (ps + (P0_AMB - ps) * (cfg.r2 / rad));
                double rho_l = RHO1_0 * std::pow((p + PINFTY1) / (P0_AMB + PINFTY1), 1.0 / GAMMA1);
                ar1 = a1 * rho_l; ar2 = a2 * RHO2_0; u = 0.0; v = 0.0;
            } else {
                double a2 = EPS_A;
                for (const auto &b : bubbles) {
                    double d = std::hypot(x - b.xc, y - b.yc) - b.R;
                    double ab = EPS_A + (1.0 - 2.0 * EPS_A) * 0.5 * (1.0 - std::tanh(d / delta));
                    a2 = std::max(a2, ab);
                }
                a1 = 1.0 - a2;
                double sh = 0.5 * (1.0 - std::tanh((x - x_shock0) / h));
                double rho_l = RHO1_0 + sh * (rho_s - RHO1_0);
                ar1 = a1 * rho_l; ar2 = a2 * RHO2_0;
                u = sh * u_s; v = 0.0; p = P0_AMB + sh * (ps - P0_AMB);
            }
            double u0, u1, u2, u3, u4, u5;
            prim_to_cons_vals(ar1, ar2, u, v, p, a1, u0, u1, u2, u3, u4, u5);
            hU[0 * N + id] = u0; hU[1 * N + id] = u1; hU[2 * N + id] = u2;
            hU[3 * N + id] = u3; hU[4 * N + id] = u4; hU[5 * N + id] = u5;
        }
    }

    // Allocate device memory
    double *dU, *dU1, *dU2, *dW, *dfx, *dfy, *dufx, *dufy, *dfax, *dfay;
    double *ddx, *ddy, *dyc, *dpw, *drate;
    uint8_t *dux, *duy;
    CUDA_CHECK(cudaMalloc(&dU, N * NV * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dU1, N * NV * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dU2, N * NV * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dW, N * NV * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dfx, N * 5 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dfy, N * 5 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dufx, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dufy, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dfax, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dfay, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ddx, nxt * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ddy, nyt * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dyc, nyt * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dux, nxt * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&duy, nyt * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&dpw, ny * sizeof(double)));

    dim3 blk2d(32, 8);
    dim3 grd_all((nxt + blk2d.x - 1) / blk2d.x, (nyt + blk2d.y - 1) / blk2d.y);
    dim3 grd_fx((nx + 1 + blk2d.x - 1) / blk2d.x, (ny + blk2d.y - 1) / blk2d.y);
    dim3 grd_fy((nx + blk2d.x - 1) / blk2d.x, (ny + 1 + blk2d.y - 1) / blk2d.y);
    dim3 grd_in((nx + blk2d.x - 1) / blk2d.x, (ny + blk2d.y - 1) / blk2d.y);
    int n_blks_all = grd_all.x * grd_all.y;
    CUDA_CHECK(cudaMalloc(&drate, n_blks_all * sizeof(double)));
    std::vector<double> h_rates(n_blks_all, 0.0);
    std::vector<double> h_pw(ny, P0_AMB);

    CUDA_CHECK(cudaMemcpy(dU, hU.data(), N * NV * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dU1, hU.data(), N * NV * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dU2, hU.data(), N * NV * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ddx, dx.data(), nxt * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ddy, dy.data(), nyt * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dyc, yc.data(), nyt * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dux, unif_x.data(), nxt * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(duy, unif_y.data(), nyt * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(d_inflow_U, inflow_U, NV * sizeof(double)));

    mkdir_p(cfg.out_dir);
    double t_end = cfg.t_end_nd * t_char;
    if (cfg.mode == "1d_contact") t_end = 4.0 * cfg.r2 / 100.0;
    else if (cfg.mode == "1d_shock") t_end = 8.0 * cfg.r2 / u_sh;
    else if (cfg.mode == "rayleigh") t_end = 1.15 * cfg.r2 * std::sqrt(RHO1_0 / ps);

    std::vector<double> snap_t;
    if (!cfg.snap_times.empty()) {
        std::stringstream ss(cfg.snap_times);
        std::string tok;
        while (std::getline(ss, tok, ','))
            if (!tok.empty()) snap_t.push_back(std::stod(tok) * t_char);
    } else if (cfg.n_snaps > 0) {
        for (int k = 0; k < cfg.n_snaps; ++k)
            snap_t.push_back(t_end * k / std::max(1, cfg.n_snaps - 1));
    }
    size_t next_snap = 0;

    std::vector<double> ts_t, ts_Vtot, ts_V1, ts_V2, ts_pw_ctr, ts_pw_max, ts_pw_max_r;
    std::vector<double> ts_Fw, ts_xp2, ts_xd2, ts_ujet2, ts_umax_axis;
    std::vector<float> wall_hist, axis_p_hist, axis_a_hist;
    std::vector<int> axis_i_list;
    if (cfg.dump_axis) {
        for (int i = NG; i < nx + NG; ++i)
            if (xc[i] >= -10.0 * cfg.r2) axis_i_list.push_back(i);
    }

    double V2_0 = (geom_s == 1) ? (4.0 / 3.0 * M_PI * std::pow(cfg.r2, 3)) : (M_PI * cfg.r2 * cfg.r2);
    double V1_0 = (cfg.eta > 1e-6) ? ((geom_s == 1) ? (4.0 / 3.0 * M_PI * std::pow(cfg.eta * cfg.r2, 3))
                                                    : (M_PI * std::pow(cfg.eta * cfg.r2, 2))) : 0.0;
    double x_mid0 = -1e9;
    if (cfg.eta > 1e-6) {
        double x2 = -cfg.gamma_w * cfg.r2, x1 = x2 - cfg.beta * cfg.r2;
        double gap = (x2 - cfg.r2) - (x1 + cfg.eta * cfg.r2);
        x_mid0 = x1 + cfg.eta * cfg.r2 + 0.5 * gap;
    }
    int j_ctr = NG;
    if (geom_s == 0) {
        double best = 1e99;
        for (int j = NG; j < ny + NG; ++j)
            if (std::abs(yc[j]) < best) { best = std::abs(yc[j]); j_ctr = j; }
    }
    int jj_ctr = j_ctr - NG;
    int wall_i = nx + NG - 1;

    double log_interval = t_end / 1200.0;
    double next_log = 0.0;
    double pw_max_center = 0.0, pw_max_global = 0.0, pw_max_r = 0.0, pw_max_t = 0.0;
    double ujet2_max = 0.0, umax_axis_all = 0.0;
    double V1_min = 1e99, V2_min = 1e99, t_c1 = 0.0, t_c2 = 0.0;
    std::vector<double> pw_peak_r(ny, 0.0), Iw_r(ny, 0.0), Ew_r(ny, 0.0), Ew_exc_r(ny, 0.0), prev_pw(ny, P0_AMB);
    double prev_t = 0.0, prev_xp2 = 0.0;
    bool has_prev_xp2 = false;

    auto launch_rhs = [&](double *dU_in, bool calc_rate) -> double {
        k_apply_bc_x<<<(ny + 127) / 128, 128>>>(dU_in, nx, ny, nxt, nyt, mode_id);
        k_apply_bc_y<<<(nxt + 127) / 128, 128>>>(dU_in, nx, ny, nxt, nyt, geom_s);
        k_cons_to_prim_rate<<<grd_all, blk2d>>>(dU_in, dW, ddx, ddy, nx, ny, nxt, nyt, calc_rate, drate);
        double max_r = 0.0;
        if (calc_rate) {
            CUDA_CHECK(cudaMemcpy(h_rates.data(), drate, n_blks_all * sizeof(double), cudaMemcpyDeviceToHost));
            for (double v : h_rates) if (v > max_r) max_r = v;
        }
        k_flux_x<<<grd_fx, blk2d>>>(dW, ddx, dux, dfx, dufx, dfax, nx, ny, nxt, nyt);
        if (ny > 1) k_flux_y<<<grd_fy, blk2d>>>(dW, ddy, duy, dfy, dufy, dfay, nx, ny, nxt, nyt);
        return max_r;
    };

    auto sample_diag = [&](double t_now, bool force_log) {
        k_extract_wall_p<<<(ny + 127) / 128, 128>>>(dU, dpw, wall_i, ny, nxt, nyt);
        CUDA_CHECK(cudaMemcpy(h_pw.data(), dpw, ny * sizeof(double), cudaMemcpyDeviceToHost));
        double dt_seg = t_now - prev_t;
        double pw_ctr = h_pw[jj_ctr], pw_mg = 0.0, pw_mr = 0.0, Fw = 0.0;
        for (int jj = 0; jj < ny; ++jj) {
            double pw = h_pw[jj];
            double y = yc[jj + NG];
            if (pw > pw_mg) { pw_mg = pw; pw_mr = y; }
            if (pw > pw_peak_r[jj]) pw_peak_r[jj] = pw;
            double dA = (geom_s == 1) ? (2.0 * M_PI * y * dy[jj + NG]) : dy[jj + NG];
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
        if (pw_mg > pw_max_global) { pw_max_global = pw_mg; pw_max_r = pw_mr; pw_max_t = t_now; }
        prev_t = t_now;

        if (!force_log && t_now < next_log) return;

        CUDA_CHECK(cudaMemcpy(hU.data(), dU, N * NV * sizeof(double), cudaMemcpyDeviceToHost));
        double Vtot = 0.0, V1 = 0.0, V2 = 0.0;
        for (int j = NG; j < ny + NG; ++j) {
            double dA = (geom_s == 1) ? (2.0 * M_PI * yc[j] * dy[j]) : dy[j];
            for (int i = NG; i < nx + NG; ++i) {
                size_t id = (size_t)j * nxt + i;
                double a2 = 1.0 - clamp_a(hU[5 * N + id]);
                if (a2 > 0.01) {
                    double dv = a2 * dx[i] * dA;
                    Vtot += dv;
                    if ((cfg.mode == "axi" || cfg.mode == "curtain") && cfg.eta > 1e-6) {
                        if (xc[i] > x_mid0) V2 += dv; else V1 += dv;
                    } else V2 += dv;
                }
            }
        }
        if (V2 < V2_min) { V2_min = V2; t_c2 = t_now; }
        if (cfg.eta > 1e-6 && V1 < V1_min) { V1_min = V1; t_c1 = t_now; }

        double umax_loc = 0.0, xp2 = 0.0, xd2 = 0.0;
        bool found2 = false;
        for (int i = NG; i < nx + NG; ++i) {
            size_t id = (size_t)j_ctr * nxt + i;
            double a2 = 1.0 - clamp_a(hU[5 * N + id]);
            if (xc[i] > x_mid0 && xc[i] < 0.0) {
                if (a2 > 0.05 && a2 < 0.95) {
                    double rho = std::max(hU[0 * N + id] + hU[1 * N + id], 1e-12);
                    double u = hU[2 * N + id] / rho;
                    if (u > umax_loc) umax_loc = u;
                }
                if (a2 >= 0.5) {
                    if (!found2) { xp2 = xc[i]; found2 = true; }
                    xd2 = xc[i];
                }
            }
        }
        if (umax_loc > umax_axis_all) umax_axis_all = umax_loc;
        double ujet = 0.0;
        if (found2 && has_prev_xp2 && !ts_t.empty() && t_now > ts_t.back() * t_char) {
            ujet = (xp2 - prev_xp2) / (t_now - ts_t.back() * t_char);
            if (ujet > 0.0 && ujet < 15.0 * u_char && ujet > ujet2_max) ujet2_max = ujet;
        }
        prev_xp2 = xp2; has_prev_xp2 = found2;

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
            for (int jj = 0; jj < ny; ++jj) wall_hist.push_back((float)(prev_pw[jj] / ps));
            for (int i : axis_i_list) {
                size_t id = (size_t)j_ctr * nxt + i;
                double ar1, ar2, u, v, p, a1, c;
                cons_to_prim_vals(hU[0 * N + id], hU[1 * N + id], hU[2 * N + id],
                                  hU[3 * N + id], hU[4 * N + id], hU[5 * N + id],
                                  ar1, ar2, u, v, p, a1, c);
                axis_p_hist.push_back((float)(p / ps));
                axis_a_hist.push_back((float)(1.0 - a1));
            }
        }
        next_log = t_now + log_interval;
    };

    double t = 0.0;
    int step = 0;
    sample_diag(0.0, true);
    while (next_snap < snap_t.size() && snap_t[next_snap] <= 1e-12) {
        CUDA_CHECK(cudaMemcpy(hU.data(), dU, N * NV * sizeof(double), cudaMemcpyDeviceToHost));
        char fn[512];
        std::snprintf(fn, sizeof(fn), "%s/snap_%03zu.bin", cfg.out_dir.c_str(), next_snap++);
        write_snapshot_host(fn, hU, nx, ny, nxt, nyt, 0.0, dx, dy, xc, yc, cfg.r2, ps, u_char);
    }

    auto t_start = std::chrono::steady_clock::now();
    while (t < t_end - 1e-15) {
        double t_lim = t_end;
        if (next_snap < snap_t.size() && snap_t[next_snap] < t_lim) t_lim = snap_t[next_snap];

        // Stage 1
        double max_r = launch_rhs(dU, true);
        double dt = cfg.cfl / std::max(max_r, 1e-12);
        if (!std::isfinite(max_r) || !std::isfinite(dt) || dt / t_char < 1.0e-10) {
            std::cerr << "[ABORT] Non-finite or collapsed dt* = " << (dt / t_char)
                      << " at step " << step << " t* = " << (t / t_char) << "\n";
            return 2;
        }
        if (t + dt > t_lim) dt = t_lim - t;
        k_rk_update<<<grd_in, blk2d>>>(dU1, dU, dU, dW, dfx, dfy, dufx, dufy, dfax, dfay,
                                       ddx, ddy, dyc, nx, ny, nxt, nyt, geom_s, 0.0, 1.0, dt);
        // Stage 2
        launch_rhs(dU1, false);
        k_rk_update<<<grd_in, blk2d>>>(dU2, dU, dU1, dW, dfx, dfy, dufx, dufy, dfax, dfay,
                                       ddx, ddy, dyc, nx, ny, nxt, nyt, geom_s, 0.75, 0.25, 0.25 * dt);
        // Stage 3
        launch_rhs(dU2, false);
        k_rk_update<<<grd_in, blk2d>>>(dU, dU, dU2, dW, dfx, dfy, dufx, dufy, dfax, dfay,
                                       ddx, ddy, dyc, nx, ny, nxt, nyt, geom_s, 1.0 / 3.0, 2.0 / 3.0, (2.0 / 3.0) * dt);

        t += dt;
        step++;
        sample_diag(t, t >= t_end - 1e-15);

        if (next_snap < snap_t.size() && std::abs(t - snap_t[next_snap]) <= 1e-12 * std::max(1.0, t_end)) {
            CUDA_CHECK(cudaMemcpy(hU.data(), dU, N * NV * sizeof(double), cudaMemcpyDeviceToHost));
            char fn[512];
            std::snprintf(fn, sizeof(fn), "%s/snap_%03zu.bin", cfg.out_dir.c_str(), next_snap++);
            write_snapshot_host(fn, hU, nx, ny, nxt, nyt, t / t_char, dx, dy, xc, yc, cfg.r2, ps, u_char);
        }
        if (cfg.print_every > 0 && step % cfg.print_every == 0) {
            std::cout << "[GPU step " << step << "] t*=" << std::fixed << std::setprecision(4) << t / t_char
                      << " dt*=" << std::scientific << std::setprecision(2) << dt / t_char
                      << std::fixed << " / " << cfg.t_end_nd
                      << " pw_max/ps=" << std::setprecision(3) << pw_max_global / ps << "\n";
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // Final contact / shock error check
    double contact_p_err = 0.0, shock_p_err = 0.0;
    CUDA_CHECK(cudaMemcpy(hU.data(), dU, N * NV * sizeof(double), cudaMemcpyDeviceToHost));
    if (cfg.mode == "1d_contact") {
        for (int i = NG; i < nx + NG; ++i) {
            size_t id = (size_t)NG * nxt + i;
            double ar1, ar2, u, v, p, a1, c;
            cons_to_prim_vals(hU[0 * N + id], hU[1 * N + id], hU[2 * N + id],
                              hU[3 * N + id], hU[4 * N + id], hU[5 * N + id],
                              ar1, ar2, u, v, p, a1, c);
            contact_p_err = std::max(contact_p_err, std::abs(p - P0_AMB) / P0_AMB);
        }
    } else if (cfg.mode == "1d_shock") {
        size_t id = (size_t)NG * nxt + wall_i;
        double ar1, ar2, u, v, p, a1, c;
        cons_to_prim_vals(hU[0 * N + id], hU[1 * N + id], hU[2 * N + id],
                          hU[3 * N + id], hU[4 * N + id], hU[5 * N + id],
                          ar1, ar2, u, v, p, a1, c);
        shock_p_err = std::abs(p - p_ref) / p_ref;
    }

    // Write outputs (exact same format as solver.cpp)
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
    double Iw_int = 0.0, Ew_int = 0.0, Ew_exc_int = 0.0, r_dam = 0.0;
    {
        std::ofstream ofs(cfg.out_dir + "/wall_profile.csv");
        ofs << std::setprecision(9);
        ofs << "r_nd,pw_peak_ps,Iw,Ew,Ew_exc\n";
        for (int j = 0; j < ny; ++j) {
            double y = yc[j + NG];
            double dA = (geom_s == 1) ? (2.0 * M_PI * y * dy[j + NG]) : dy[j + NG];
            if (geom_s == 0 || std::abs(y) <= 4.0 * cfg.r2) {
                Iw_int += Iw_r[j] * dA;
                Ew_int += Ew_r[j] * dA;
                Ew_exc_int += Ew_exc_r[j] * dA;
            }
            if (pw_peak_r[j] > 4.0 * p_ref && std::abs(y) / cfg.r2 > r_dam) r_dam = std::abs(y) / cfg.r2;
            ofs << y / cfg.r2 << "," << pw_peak_r[j] / ps << "," << Iw_r[j] << "," << Ew_r[j] << "," << Ew_exc_r[j] << "\n";
        }
    }
    if (cfg.dump_axis) {
        std::ofstream ofs(cfg.out_dir + "/axis_wall_hist.bin", std::ios::binary);
        int32_t nt = (int32_t)ts_t.size(), ny_w = ny, nx_a = (int32_t)axis_i_list.size();
        ofs.write((char *)&nt, 4); ofs.write((char *)&ny_w, 4); ofs.write((char *)&nx_a, 4);
        std::vector<float> tmp(nt);
        for (int k = 0; k < nt; ++k) tmp[k] = (float)ts_t[k];
        ofs.write((char *)tmp.data(), nt * sizeof(float));
        tmp.resize(ny_w);
        for (int j = 0; j < ny_w; ++j) tmp[j] = (float)(yc[j + NG] / cfg.r2);
        ofs.write((char *)tmp.data(), ny_w * sizeof(float));
        tmp.resize(nx_a);
        for (int k = 0; k < nx_a; ++k) tmp[k] = (float)(xc[axis_i_list[k]] / cfg.r2);
        ofs.write((char *)tmp.data(), nx_a * sizeof(float));
        ofs.write((char *)wall_hist.data(), wall_hist.size() * sizeof(float));
        ofs.write((char *)axis_p_hist.data(), axis_p_hist.size() * sizeof(float));
        ofs.write((char *)axis_a_hist.data(), axis_a_hist.size() * sizeof(float));
    }

    double Iw_max = *std::max_element(Iw_r.begin(), Iw_r.end());
    double Ew_max = *std::max_element(Ew_r.begin(), Ew_r.end());
    double Ew_exc_max = *std::max_element(Ew_exc_r.begin(), Ew_exc_r.end());
    {
        std::ofstream ofs(cfg.out_dir + "/summary.json");
        ofs << std::setprecision(10);
        ofs << "{\n";
        ofs << "  \"mode\": \"" << cfg.mode << "\",\n";
        ofs << "  \"curtain_type\": \"" << cfg.curtain_type << "\",\n";
        ofs << "  \"backend\": \"CUDA_FP64_RTX3050\",\n";
        ofs << "  \"nr\": " << cfg.nr << ",\n";
        ofs << "  \"nx\": " << nx << ", \"ny\": " << ny << ",\n";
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
        ofs << "  \"gamma2\": " << cfg.gamma2 << ",\n";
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
        ofs << "  \"num_ush\": " << u_sh << "\n";
        ofs << "}\n";
    }
    std::cout << "DONE [GPU " << cfg.out_dir << "] " << nx << "x" << ny
              << " steps=" << step << " wall_s=" << std::fixed << std::setprecision(2) << elapsed
              << " pw_max/ps=" << std::setprecision(4) << pw_max_global / ps
              << " (ctr=" << pw_max_center / ps << ") tc2*=" << t_c2 / t_char
              << " tc1*=" << (cfg.eta > 1e-6 ? t_c1 / t_char : 0.0) << "\n";

    cudaFree(dU); cudaFree(dU1); cudaFree(dU2); cudaFree(dW);
    cudaFree(dfx); cudaFree(dfy); cudaFree(dufx); cudaFree(dufy);
    cudaFree(dfax); cudaFree(dfay); cudaFree(ddx); cudaFree(ddy);
    cudaFree(dyc); cudaFree(dux); cudaFree(duy); cudaFree(dpw); cudaFree(drate);
    return 0;
}
