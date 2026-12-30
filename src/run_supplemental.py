"""Supplemental GPU simulation orchestrator for shock-bubble-layer extensions.

Reproduces the four supplemental GPU suites beyond the main Campaigns A/B/C:
  --eta172     Fine Regime II-III onset-cliff column (eta = 1.72, N_R = 32)
  --gamma2     All-regime gas polytropic exponent sweep (gamma_2 in {1.15, 1.25, 1.67})
  --beta2      Second independent 2D curtain separation sweep (beta = 2.0, N_R = 24)
  --curt-grid  2D curtain grid convergence at lambda_y = 6.5 (N_R = 36 and single N_R = 48)
  --all        Run all four suites sequentially

Note: Aggregated summary archives (data/campaign_b_results.json,
data/gamma2_sensitivity.json, data/curtain_beta2_results.json, and
data/validation/curtain_grid_convergence.json) are shipped pre-computed in the
repository. In the published dataset, curtain_grid_single_nr48 was omitted
because it exceeded the original 360 s batch timeout; it is included here with
a 900 s timeout for optional full reproduction.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOLVER_GPU = os.path.join(ROOT, "src", "solver_gpu")
DATA_DIR = os.path.join(ROOT, "data")


def build_eta172_jobs():
    base = os.path.join(DATA_DIR, "campaign_b")
    jobs = []
    for beta in (3.20, 3.70, 4.20, 4.90):
        name = f"tandem_eta1.72_beta{beta:.2f}_gw1.50_ps353"
        args = [
            "--mode", "axi", "--nr", "32", "--gamma_w", "1.5",
            "--eta", "1.72", "--beta", f"{beta:.2f}",
            "--ps_ratio", "353", "--t_end_nd", "4.6", "--far_extent", "12.0",
        ]
        jobs.append((name, args, os.path.join(base, name)))
    return jobs


def build_gamma2_jobs():
    base = os.path.join(DATA_DIR, "gamma2_sensitivity")
    specs = []
    for g2 in (1.15, 1.25, 1.67):
        specs.append((f"single_g2_{g2:.2f}", 0.0, 2.6, 2.6, g2))
        specs.append((f"tandem_eta1.80_beta3.70_g2_{g2:.2f}", 1.8, 3.7, 4.6, g2))
    for g2 in (1.15, 1.67):
        specs.append((f"tandem_focus_g2_{g2:.2f}", 1.0, 2.4, 3.4, g2))
        specs.append((f"tandem_shield_g2_{g2:.2f}", 1.5, 2.9, 4.0, g2))

    jobs = []
    for name, eta, beta, t_end, g2 in specs:
        args = [
            "--mode", "axi", "--nr", "32", "--gamma_w", "1.5",
            "--eta", str(eta), "--beta", str(beta),
            "--ps_ratio", "353", "--t_end_nd", str(t_end),
            "--far_extent", "12.0", "--gamma2", f"{g2:.2f}",
        ]
        jobs.append((name, args, os.path.join(base, name)))
    return jobs


def build_beta2_jobs():
    base = os.path.join(DATA_DIR, "curtain_beta2")
    jobs = []
    for ly, t_end in ((3.2, 12.0), (4.0, 9.5), (5.0, 8.0), (6.5, 7.0)):
        for ctype in ("aligned", "staggered"):
            name = f"curt_{ctype}_ly{ly:.1f}_eta1.0_beta2.0"
            args = [
                "--mode", "curtain", "--curtain_type", ctype, "--nr", "24",
                "--gamma_w", "1.5", "--eta", "1.0", "--beta", "2.0",
                "--lambda_y", f"{ly:.1f}", "--ps_ratio", "353",
                "--t_end_nd", f"{t_end:.1f}", "--far_extent", "20.0",
            ]
            jobs.append((name, args, os.path.join(base, name)))
    return jobs


def build_curt_grid_jobs():
    base = os.path.join(DATA_DIR, "validation")
    specs = [
        ("curtain_grid_single_nr36", "single", 36, 0.0),
        ("curtain_grid_aligned_nr36", "aligned", 36, 1.0),
        ("curtain_grid_staggered_nr36", "staggered", 36, 1.0),
        ("curtain_grid_single_nr48", "single", 48, 0.0),
    ]
    jobs = []
    for name, ctype, nr, eta in specs:
        args = [
            "--mode", "curtain", "--curtain_type", ctype, "--nr", str(nr),
            "--gamma_w", "1.5", "--eta", str(eta), "--beta", "2.6",
            "--lambda_y", "6.5", "--ps_ratio", "353",
            "--t_end_nd", "7.0", "--far_extent", "20.0",
        ]
        jobs.append((name, args, os.path.join(base, name)))
    return jobs


def run_job(name, args, out_dir, force=False, timeout_s=900):
    summary_path = os.path.join(out_dir, "summary.json")
    if os.path.exists(summary_path) and not force:
        with open(summary_path) as f:
            s = json.load(f)
        print(f"[SKIP] {name}: cached (pw_max/ps={s['pw_max_global_ps']:.3f})", flush=True)
        return True

    if force and os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    cmd = [SOLVER_GPU] + args + ["--out_dir", out_dir, "--print_every", "0"]
    t0 = time.time()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout_s)
        rc = res.returncode
        err = (res.stderr or "")[-240:].strip().replace("\n", " | ")
    except subprocess.TimeoutExpired:
        rc = -9
        err = f"timeout > {timeout_s}s"
    dt = time.time() - t0

    if rc == 0 and os.path.exists(summary_path):
        with open(summary_path) as f:
            s = json.load(f)
        print(
            f"[OK {dt:6.1f}s] {name}: pw_max/ps={s['pw_max_global_ps']:.3f} "
            f"tc2*={s['t_c2_nd']:.3f} Ew_exc={s['Ew_exc_int']:.4f}",
            flush=True,
        )
        return True
    print(f"[FAIL rc={rc} {dt:5.1f}s] {name}: {err}", flush=True)
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Run supplemental FP64 CUDA GPU verification suites."
    )
    parser.add_argument("--eta172", action="store_true", help="Run eta=1.72 onset-cliff column (4 runs)")
    parser.add_argument("--gamma2", action="store_true", help="Run all-regime gamma_2 sweep (10 runs)")
    parser.add_argument("--beta2", action="store_true", help="Run beta=2.0 curtain sweep (8 runs)")
    parser.add_argument("--curt-grid", action="store_true", help="Run curtain grid convergence (4 runs)")
    parser.add_argument("--all", action="store_true", help="Run all supplemental suites")
    parser.add_argument("--force", action="store_true", help="Re-run even if summary.json exists")
    args = parser.parse_args()

    selected = []
    if args.all or args.eta172:
        selected.append(("eta=1.72 onset cliff", build_eta172_jobs()))
    if args.all or args.gamma2:
        selected.append(("All-regime gamma_2 sensitivity", build_gamma2_jobs()))
    if args.all or args.beta2:
        selected.append(("2D curtain beta=2.0 sweep", build_beta2_jobs()))
    if args.all or args.curt_grid:
        selected.append(("2D curtain grid convergence", build_curt_grid_jobs()))

    if not selected:
        parser.print_help()
        return 1

    if not os.path.isfile(SOLVER_GPU):
        print(f"Error: CUDA solver binary not found at {SOLVER_GPU}. Run ./reproduce_all.sh --build first.", file=sys.stderr)
        return 1

    total, ok = 0, 0
    for label, jobs in selected:
        print(f"\n=== {label} ({len(jobs)} jobs) ===", flush=True)
        for name, jargs, out_dir in jobs:
            total += 1
            if run_job(name, jargs, out_dir, force=args.force):
                ok += 1
    print(f"\n=== Supplemental suites complete: {ok}/{total} succeeded ===", flush=True)
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
