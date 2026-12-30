"""Parallel campaign orchestrator for shock-bubble-layer simulations.

Runs Campaigns A (single-bubble baselines), B (axisymmetric tandem bubble pair phase diagram
+ sensitivity sweeps + 3 high-res flagship runs), and C (2D periodic aligned vs. staggered
bubble curtains + multi-row depth study + 2 high-res flagship runs).
Uses ProcessPoolExecutor with OMP_NUM_THREADS=1 per solver process for maximum throughput.
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOLVER = os.path.join(ROOT, "src", "solver")
SOLVER_GPU = os.path.join(ROOT, "src", "solver_gpu")
DATA_DIR = os.path.join(ROOT, "data")


def run_job(job):
    name, args, out_dir, omp_threads = job
    use_gpu = (omp_threads == 0)
    summary_path = os.path.join(out_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            s = json.load(f)
        return name, s, True
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["OMP_NUM_THREADS"] = "1"
    exe = SOLVER_GPU if use_gpu else SOLVER
    for attempt, extra in enumerate([[], ["--cfl", "0.15"]]):
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir, exist_ok=True)
        cmd = [exe] + args + extra + ["--out_dir", out_dir, "--print_every", "0"]
        t0 = time.time()
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=360)
            rc = res.returncode
            err_msg = (res.stderr or "")[-240:].strip().replace("\n", " | ")
        except subprocess.TimeoutExpired:
            rc = -9
            err_msg = "timeout > 360s"
        dt = time.time() - t0
        if rc == 0 and os.path.exists(summary_path):
            with open(summary_path) as f:
                s = json.load(f)
            tag = "OK" if attempt == 0 else "OK-CFL0.15"
            print(f"[{tag} {dt:5.1f}s] {name}: pw_max/ps={s['pw_max_global_ps']:.3f} (ctr={s['pw_max_center_ps']:.3f}) "
                  f"tc2*={s['t_c2_nd']:.3f} tc1*={s['t_c1_nd']:.3f} uj={s['ujet2_max_uc']:.2f}", flush=True)
            return name, s, False
        print(f"[RETRY {attempt+1} rc={rc} {dt:4.1f}s] {name}: {err_msg}", flush=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    print(f"[FAILED] {name} (dropped after cfl=0.15 retry)", flush=True)
    return name, None, False


def build_campaign_a(nr=48):
    jobs = []
    base = os.path.join(DATA_DIR, "campaign_a")
    # Stand-off sweep at ps/p0 = 353
    for gw in [1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 5.0]:
        t_end = 2.5 if gw <= 2.0 else (3.2 if gw <= 3.0 else 4.0)
        name = f"single_gw{gw:.2f}_ps353"
        args = ["--mode", "axi", "--nr", str(nr), "--gamma_w", str(gw),
                "--eta", "0.0", "--ps_ratio", "353", "--t_end_nd", str(t_end),
                "--far_extent", "12.0"]
        jobs.append((name, args, os.path.join(base, name), 1))
    # Shock strength sweep at gamma_w = 1.5
    for psr in [150, 710]:
        t_end = 2.8 if psr == 150 else 2.2
        name = f"single_gw1.50_ps{psr}"
        args = ["--mode", "axi", "--nr", str(nr), "--gamma_w", "1.5",
                "--eta", "0.0", "--ps_ratio", str(psr), "--t_end_nd", str(t_end),
                "--far_extent", "12.0"]
        jobs.append((name, args, os.path.join(base, name), 1))
    return jobs


def build_campaign_b(nr=32):
    jobs = []
    base = os.path.join(DATA_DIR, "campaign_b")
    # Same-resolution single-bubble baselines so A = pw_max / pw_max^(0) is grid-bias free!
    for gw, psr, tend in [(1.5, 353, 2.5), (1.15, 353, 2.5), (2.2, 353, 3.0), (1.5, 150, 2.8), (1.5, 710, 2.2)]:
        name = f"ref_single_gw{gw:.2f}_ps{psr}"
        args = ["--mode", "axi", "--nr", str(nr), "--gamma_w", str(gw),
                "--eta", "0.0", "--ps_ratio", str(psr), "--t_end_nd", str(tend),
                "--far_extent", "12.0"]
        jobs.append((name, args, os.path.join(base, name), 1))
    # Core (eta, beta) matrix at gamma_w = 1.5, ps/p0 = 353
    # 7 eta x 6 beta = 42 runs
    etas = [0.4, 0.6, 0.75, 1.0, 1.25, 1.5, 1.8]
    for eta in etas:
        bmin = round(1.0 + eta + 0.4, 2)
        betas = [round(bmin + off, 2) for off in [0.0, 0.5, 1.0, 1.75, 2.75, 3.8]]
        betas = [min(b, 6.8) for b in betas]
        # Ensure uniqueness
        seen = set()
        for beta in betas:
            if beta in seen:
                continue
            seen.add(beta)
            t_end = max(2.8, min(4.8, 1.9 + 0.45 * (beta + eta)))
            name = f"tandem_eta{eta:.2f}_beta{beta:.2f}_gw1.50_ps353"
            args = ["--mode", "axi", "--nr", str(nr), "--gamma_w", "1.5",
                    "--eta", str(eta), "--beta", str(beta), "--ps_ratio", "353",
                    "--t_end_nd", f"{t_end:.2f}", "--far_extent", "12.0"]
            jobs.append((name, args, os.path.join(base, name), 1))

    # Sensitivity: gamma_w in {1.15, 2.2} at 4 representative (eta, beta)
    rep_gw = [(0.6, 2.0), (0.75, 2.15), (1.0, 2.9), (1.5, 2.9)]
    for gw in [1.15, 2.2]:
        for eta, beta in rep_gw:
            t_end = max(2.8, min(4.8, 1.9 + 0.45 * (beta + eta) + 0.35 * (gw - 1.5)))
            name = f"tandem_eta{eta:.2f}_beta{beta:.2f}_gw{gw:.2f}_ps353"
            args = ["--mode", "axi", "--nr", str(nr), "--gamma_w", str(gw),
                    "--eta", str(eta), "--beta", str(beta), "--ps_ratio", "353",
                    "--t_end_nd", f"{t_end:.2f}", "--far_extent", "12.0"]
            jobs.append((name, args, os.path.join(base, name), 1))

    # Sensitivity: ps/p0 in {150, 710} at 3 representative (eta, beta)
    rep_ps = [(0.6, 2.0), (1.0, 2.9), (1.5, 2.9)]
    for psr in [150, 710]:
        for eta, beta in rep_ps:
            t_end = max(2.8, min(5.0, 1.9 + 0.45 * (beta + eta) + (0.45 if psr == 150 else -0.3)))
            name = f"tandem_eta{eta:.2f}_beta{beta:.2f}_gw1.50_ps{psr}"
            args = ["--mode", "axi", "--nr", str(nr), "--gamma_w", "1.5",
                    "--eta", str(eta), "--beta", str(beta), "--ps_ratio", str(psr),
                    "--t_end_nd", f"{t_end:.2f}", "--far_extent", "12.0"]
            jobs.append((name, args, os.path.join(base, name), 1))
    return jobs


def build_campaign_c(nr=24):
    jobs = []
    base = os.path.join(DATA_DIR, "campaign_c")
    # 6 single-row baselines with pitch-adapted t_end_nd for full collapse
    single_specs = [(2.6, 11.0), (3.2, 10.5), (4.0, 8.5), (5.0, 7.0), (6.5, 6.0), (8.0, 5.5)]
    for ly, t_end in single_specs:
        name = f"curt_single_ly{ly:.1f}_eta0.0"
        args = ["--mode", "curtain", "--curtain_type", "single", "--nr", str(nr),
                "--gamma_w", "1.5", "--eta", "0.0", "--beta", "2.6", "--lambda_y", str(ly),
                "--ps_ratio", "353", "--t_end_nd", f"{t_end:.1f}", "--far_extent", "20.0"]
        jobs.append((name, args, os.path.join(base, name), 1))
    # 12 two-row aligned vs staggered, eta=1.0, beta=2.6
    two_specs = [(2.6, 13.0), (3.2, 12.0), (4.0, 9.5), (5.0, 8.0), (6.5, 7.0), (8.0, 6.5)]
    for ly, t_end in two_specs:
        for ctype in ["aligned", "staggered"]:
            name = f"curt_{ctype}_ly{ly:.1f}_eta1.0"
            args = ["--mode", "curtain", "--curtain_type", ctype, "--nr", str(nr),
                    "--gamma_w", "1.5", "--eta", "1.0", "--beta", "2.6", "--lambda_y", str(ly),
                    "--ps_ratio", "353", "--t_end_nd", f"{t_end:.1f}", "--far_extent", "20.0"]
            jobs.append((name, args, os.path.join(base, name), 1))
    # 8 two-row size-ratio sweep: eta in {0.6, 1.4} at ly in {4.0, 6.5}
    size_specs = [(0.6, 2.6, 4.0, 9.5), (0.6, 2.6, 6.5, 7.0),
                  (1.4, 2.8, 4.0, 11.5), (1.4, 2.8, 6.5, 8.5)]
    for eta, beta, ly, t_end in size_specs:
        for ctype in ["aligned", "staggered"]:
            name = f"curt_{ctype}_ly{ly:.1f}_eta{eta:.1f}"
            args = ["--mode", "curtain", "--curtain_type", ctype, "--nr", str(nr),
                    "--gamma_w", "1.5", "--eta", str(eta), "--beta", str(beta), "--lambda_y", str(ly),
                    "--ps_ratio", "353", "--t_end_nd", f"{t_end:.1f}", "--far_extent", "20.0"]
            jobs.append((name, args, os.path.join(base, name), 1))
    # 2 three-row depth runs at eta=1.0, beta=2.6, ly=5.0
    for ctype in ["aligned3", "staggered3"]:
        name = f"curt_{ctype}_ly5.0_eta1.0"
        args = ["--mode", "curtain", "--curtain_type", ctype, "--nr", str(nr),
                "--gamma_w", "1.5", "--eta", "1.0", "--beta", "2.6", "--lambda_y", "5.0",
                "--ps_ratio", "353", "--t_end_nd", "10.5", "--far_extent", "20.0"]
        jobs.append((name, args, os.path.join(base, name), 1))
    return jobs


def run_parallel(jobs, label, max_workers=14):
    print(f"\n=== Running {label}: {len(jobs)} jobs with {max_workers} parallel workers ===", flush=True)
    t0 = time.time()
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            name, s, cached = fut.result()
            if s is not None:
                results[name] = s
    print(f"=== Finished {label} ({len(results)}/{len(jobs)} succeeded) in {time.time() - t0:.1f}s ===", flush=True)
    return results


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    use_gpu = ("--gpu" in sys.argv)
    nr_a = 48
    nr_b = 32
    nr_c = 24 if use_gpu else 24
    def set_backend(jobs):
        if use_gpu:
            return [(n, a, d, 0) for (n, a, d, _) in jobs]
        return jobs
    if mode in ("all", "a"):
        res_a = run_parallel(set_backend(build_campaign_a(nr_a)), "Campaign A (Single baselines)", max_workers=(2 if use_gpu else 9))
        with open(os.path.join(DATA_DIR, "campaign_a_results.json"), "w") as f:
            json.dump(res_a, f, indent=2)
    if mode in ("all", "b"):
        res_b = run_parallel(set_backend(build_campaign_b(nr_b)), "Campaign B (Tandem axisymmetric)", max_workers=(2 if use_gpu else 14))
        with open(os.path.join(DATA_DIR, "campaign_b_results.json"), "w") as f:
            json.dump(res_b, f, indent=2)
    if mode in ("all", "c"):
        res_c = run_parallel(set_backend(build_campaign_c(nr_c)), "Campaign C (2D periodic curtains)", max_workers=(1 if use_gpu else 14))
        with open(os.path.join(DATA_DIR, "campaign_c_results.json"), "w") as f:
            json.dump(res_c, f, indent=2)


if __name__ == "__main__":
    main()
