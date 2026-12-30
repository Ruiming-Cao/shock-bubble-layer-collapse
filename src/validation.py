"""Verification and benchmark validation suite for the 5-equation WENO5-Z/HLLC solver.

Benchmarks:
  1. 1D isolated liquid-gas contact advection (Abgrall equilibrium test)
  2. 1D planar shock propagation and rigid-wall reflection vs. exact stiffened-gas Rankine-Hugoniot
  3. Axisymmetric free-field Rayleigh collapse vs. Keller-Miksis ODE
  4. Single shock-collapsed bubble near a rigid wall (Johnsen & Colonius 2009)
     + grid convergence (NR = 40, 64, 96, 128) and Richardson extrapolation.
"""
import json
import os
import subprocess
import sys
import numpy as np
from scipy.integrate import solve_ivp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOLVER = os.path.join(ROOT, "src", "solver")
VAL_DIR = os.path.join(ROOT, "data", "validation")
os.makedirs(VAL_DIR, exist_ok=True)

GAMMA1 = 6.68
PINF1 = 4.05e8
RHO1_0 = 1000.0
GAMMA2 = 1.4
P0 = 1.0e5
C0 = np.sqrt(GAMMA1 * (P0 + PINF1) / RHO1_0)


def run_case(args, out_dir):
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["OMP_NUM_THREADS"] = "1"
    cmd = [SOLVER] + args + ["--out_dir", out_dir, "--print_every", "0"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    print(res.stdout.strip())
    with open(os.path.join(out_dir, "summary.json")) as f:
        return json.load(f)


def exact_rh(ps):
    Pis = (ps + PINF1) / (P0 + PINF1)
    rho_s = RHO1_0 * ((GAMMA1 + 1) * Pis + (GAMMA1 - 1)) / ((GAMMA1 - 1) * Pis + (GAMMA1 + 1))
    u_sh = C0 * np.sqrt(0.5 * (GAMMA1 + 1) / GAMMA1 * (Pis - 1) + 1.0)
    u_s = (ps - P0) / (RHO1_0 * u_sh)
    c_s = np.sqrt(GAMMA1 * (ps + PINF1) / rho_s)
    pr = ps + rho_s * c_s * u_s
    for _ in range(40):
        Pi = (pr + PINF1) / (ps + PINF1)
        coef = 0.5 * (GAMMA1 + 1) / GAMMA1
        rad = coef * (Pi - 1) + 1.0
        ush_r = c_s * np.sqrt(rad)
        dush_dp = c_s * 0.5 / np.sqrt(rad) * coef / (ps + PINF1)
        f = (pr - ps) / (rho_s * ush_r) - u_s
        df = (ush_r - (pr - ps) * dush_dp) / (rho_s * ush_r**2)
        step = f / df
        pr -= step
        if abs(step) < 1e-9 * pr:
            break
    return rho_s, u_s, u_sh, c_s, pr


def solve_keller_miksis(R0=1e-3, p_inf=100e5, p0=1e5, t_end_factor=1.15):
    t_char = R0 * np.sqrt(RHO1_0 / p_inf)
    t_end = t_end_factor * t_char
    c_inf = np.sqrt(GAMMA1 * (p_inf + PINF1) / RHO1_0)

    def rhs(t, y):
        R, Rdot = y
        R = max(R, 1e-6 * R0)
        pb = p0 * (R0 / R) ** (3.0 * GAMMA2)
        dpb_dt = -3.0 * GAMMA2 * p0 * (R0 / R) ** (3.0 * GAMMA2) * (Rdot / R)
        M = Rdot / c_inf
        coef = (1.0 - M) * R
        num = (1.0 + M) * (pb - p_inf) / RHO1_0 + (R / (RHO1_0 * c_inf)) * dpb_dt - 1.5 * (1.0 - M / 3.0) * Rdot**2
        Rddot = num / coef
        return [Rdot, Rddot]

    t_eval = np.linspace(0.0, t_end, 1000)
    sol = solve_ivp(rhs, (0.0, t_end), [R0, 0.0], t_eval=t_eval, rtol=1e-10, atol=1e-12, max_step=t_end / 500)
    R_norm = sol.y[0] / R0
    idx_min = int(np.argmin(R_norm))
    tc_nd = sol.t[idx_min] / t_char
    return sol.t / t_char, R_norm, tc_nd


def richardson(f_c, f_m, f_f, r1, r2):
    """Observed order p and Richardson extrapolated value from 3 non-uniform grids
    (coarse, med, fine) using the exact Celik et al. (2008) formula:
      r1 = h_c / h_m,  r2 = h_m / h_f.
    Returns (np.nan, f_f, np.nan) if convergence is non-monotone or outside [0.05, 6.0].
    """
    e32 = f_m - f_c
    e21 = f_f - f_m
    if abs(e21) < 1e-12 or e32 * e21 <= 0:
        return np.nan, float(f_f), np.nan
    ratio = e32 / e21
    from scipy.optimize import brentq
    def g(p):
        return (r2**p) * (r1**p - 1.0) / (r2**p - 1.0) - ratio
    try:
        if g(0.05) * g(6.0) < 0:
            p = brentq(g, 0.05, 6.0)
        else:
            return np.nan, float(f_f), np.nan
    except Exception:
        return np.nan, float(f_f), np.nan
    f_ext = f_f + (f_f - f_m) / (r2**p - 1.0)
    err_pct = 100.0 * abs(f_ext - f_f) / max(abs(f_ext), 1e-12)
    return float(p), float(f_ext), float(err_pct)


def main():
    report = {}

    print("=== BENCHMARK 1: 1D Contact Advection (Abgrall Test) ===")
    s1 = run_case(["--mode", "1d_contact", "--nr", "100"], os.path.join(VAL_DIR, "b1_contact"))
    report["b1_contact_p_err"] = s1["contact_p_err"]
    print(f"  Max |p - p0|/p0 = {s1['contact_p_err']:.3e} (PASS < 1e-8: {s1['contact_p_err'] < 1e-8})")

    print("=== BENCHMARK 2: 1D Shock Reflection (ps/p0 = 353) ===")
    ps = 353.0 * P0
    rho_s, u_s, u_sh, c_s, p_ref = exact_rh(ps)
    s2 = run_case(["--mode", "1d_shock", "--nr", "64", "--ps_ratio", "353"], os.path.join(VAL_DIR, "b2_shock"))
    report["b2_shock_p_err"] = s2["shock_p_err"]
    report["b2_p_ref_exact_MPa"] = p_ref / 1e6
    report["b2_u_sh_exact_ms"] = u_sh
    report["b2_u_s_exact_ms"] = u_s
    print(f"  Reflected wall pressure error = {s2['shock_p_err']:.3e} (p_ref={p_ref/1e6:.2f} MPa, u_sh={u_sh:.2f} m/s)")

    print("=== BENCHMARK 3: Axisymmetric Free-Field Rayleigh Collapse vs Keller-Miksis ===")
    t_km, R_km, tc_km = solve_keller_miksis(R0=1e-3, p_inf=353e5, p0=1e5, t_end_factor=1.15)
    np.savez(os.path.join(VAL_DIR, "keller_miksis.npz"), t_nd=t_km, R_nd=R_km, tc_nd=tc_km)
    s3 = run_case(["--mode", "rayleigh", "--nr", "48", "--ps_ratio", "353", "--far_extent", "12.0"], os.path.join(VAL_DIR, "b3_rayleigh"))
    ts3 = np.genfromtxt(os.path.join(VAL_DIR, "b3_rayleigh", "time_series.csv"), delimiter=",", names=True)
    R_dns = np.cbrt(np.maximum(ts3["V2"], 1e-12))
    idx_min = int(np.argmin(R_dns))
    tc_dns = ts3["t_nd"][idx_min]
    tc_err = 100.0 * abs(tc_dns - tc_km) / tc_km
    report["b3_tc_km"] = float(tc_km)
    report["b3_tc_dns"] = float(tc_dns)
    report["b3_tc_err_pct"] = float(tc_err)
    print(f"  Keller-Miksis tc* = {tc_km:.4f}, DNS tc* = {tc_dns:.4f}, err = {tc_err:.2f}%")

    print("=== BENCHMARK 4a: Grid Convergence (Single Bubble, gamma_w=1.5, ps/p0=353) ===")
    import concurrent.futures
    grids = [32, 48, 64, 96]
    def _run_b4a(nr):
        return nr, run_case(["--mode", "axi", "--nr", str(nr), "--gamma_w", "1.5", "--eta", "0.0",
                             "--ps_ratio", "353", "--t_end_nd", "2.6"],
                            os.path.join(VAL_DIR, f"b4_grid_single_nr{nr}"))
    def _run_b4b(nr):
        return nr, run_case(["--mode", "axi", "--nr", str(nr), "--gamma_w", "1.5", "--eta", "0.75",
                             "--beta", "2.4", "--ps_ratio", "353", "--t_end_nd", "3.4"],
                            os.path.join(VAL_DIR, f"b4_grid_tandem_nr{nr}"))
    g_map = {}
    g2_map = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        futs_a = [ex.submit(_run_b4a, nr) for nr in grids]
        futs_b = [ex.submit(_run_b4b, nr) for nr in [32, 48, 64]]
        for f in futs_a:
            nr, sr = f.result()
            g_map[nr] = sr
        for f in futs_b:
            nr, sr = f.result()
            g2_map[nr] = sr
    g_res = [g_map[nr] for nr in grids]
    g2_res = [g2_map[nr] for nr in [32, 48, 64]]
    report["b4_grid_single"] = g_res
    report["b4_grid_tandem"] = g2_res
    report["b4_richardson"] = {}
    for key in ["t_c2_nd", "pw_max_global_ps", "Iw_center", "Ew_exc_int", "umax_axis_uc"]:
        p_ord, f_ext, err_pct = richardson(g_res[1][key], g_res[2][key], g_res[3][key], 64/48, 96/64)
        report["b4_richardson"][key] = {"p": p_ord, "f_ext": f_ext, "err_pct": err_pct}
        print(f"  {key}: NR32={g_res[0][key]:.4f}, NR48={g_res[1][key]:.4f}, NR64={g_res[2][key]:.4f}, NR96={g_res[3][key]:.4f} | p={p_ord:.2f}, ext={f_ext:.4f}, err={err_pct:.2f}%")
    print("=== BENCHMARK 4b: Grid Convergence (Tandem Focusing, eta=0.75, beta=2.4, gamma_w=1.5) ===")
    for key in ["t_c2_nd", "pw_max_global_ps", "Iw_center", "Ew_exc_int", "umax_axis_uc"]:
        p_ord, f_ext, err_pct = richardson(g2_res[0][key], g2_res[1][key], g2_res[2][key], 48/32, 64/48)
        print(f"  {key}: NR32={g2_res[0][key]:.4f}, NR48={g2_res[1][key]:.4f}, NR64={g2_res[2][key]:.4f} | p={p_ord:.2f}, ext={f_ext:.4f}, err={err_pct:.2f}%")

    with open(os.path.join(VAL_DIR, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("Saved validation_report.json")


if __name__ == "__main__":
    main()
