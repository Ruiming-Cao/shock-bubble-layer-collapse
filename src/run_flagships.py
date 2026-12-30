"""High-resolution GPU flagship simulations with 2D field snapshots and x-t axis/wall histories.

Runs 6 flagship cases on RTX 3050 (CUDA FP64, NR = 64):
  1. flag_single         : Single-bubble baseline (eta=0, gamma_w=1.5)
  2. flag_focus          : Regime I  — Primary Cascade Focusing (eta=1.00, beta=2.40)
  3. flag_shield         : Regime II — Optimal Acoustic Shielding (eta=1.50, beta=2.90)
  4. flag_backfire       : Regime III— Giant-Bubble Shielding Backfire (eta=1.80, beta=3.70)
  5. flag_curt_aligned   : 2D periodic aligned curtain at sharpest contrast pitch
  6. flag_curt_staggered : 2D periodic staggered curtain at identical void fraction
"""
import json
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOLVER_GPU = os.path.join(ROOT, "src", "solver_gpu")
DATA_DIR = os.path.join(ROOT, "data")
FLAG_DIR = os.path.join(DATA_DIR, "flagships")
os.makedirs(FLAG_DIR, exist_ok=True)


def run_flag(name, args, out_dir):
    sum_path = os.path.join(out_dir, "summary.json")
    if os.path.exists(sum_path):
        print(f"[CACHED] {name}")
        with open(sum_path) as f:
            return json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    cmd = [SOLVER_GPU] + args + ["--out_dir", out_dir, "--dump_axis", "--print_every", "0"]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"{name} failed:\n{res.stderr}\n{res.stdout}")
    print(f"[FLAGSHIP {time.time()-t0:5.1f}s] {res.stdout.strip()}", flush=True)
    with open(sum_path) as f:
        return json.load(f)


def main():
    with open(os.path.join(DATA_DIR, "theory_analysis.json")) as f:
        th = json.load(f)

    focus_case = th["extrema"]["focus"]
    shield_case = th["extrema"]["shield"]
    backfire_case = th["extrema"]["backfire"]

    # Pick sharpest staggered vs aligned contrast pitch for eta=1.0 (preferring ly >= 4.0)
    c_rows = [r for r in th["curtain_rows"] if abs(r["eta"] - 1.0) < 0.05 and r["curtain_type"] in ("aligned", "staggered") and r["lambda_y"] >= 3.9]
    by_ly = {}
    for r in c_rows:
        by_ly.setdefault(r["lambda_y"], {})[r["curtain_type"]] = r
    t_end_map = {2.6: 13.0, 3.2: 12.0, 4.0: 9.5, 5.0: 8.0, 6.5: 7.0, 8.0: 6.5}
    best_ly, best_ratio = 5.0, 0.0
    for ly, d in by_ly.items():
        if "aligned" in d and "staggered" in d:
            ratio = d["staggered"]["A_pw"] / max(d["aligned"]["A_pw"], 1e-6)
            if abs(np.log(max(ratio, 1e-6))) > abs(np.log(max(best_ratio, 1e-6))) if best_ratio > 0 else True:
                best_ratio = ratio
                best_ly = ly
    curt_t_end = t_end_map.get(round(best_ly, 1), 8.5)

    nr_flag_axi = 64
    nr_flag_curt = 48
    jobs = [
        ("flag_single", ["--mode", "axi", "--nr", str(nr_flag_axi), "--gamma_w", "1.5", "--eta", "0.0",
                         "--ps_ratio", "353", "--t_end_nd", "2.6", "--far_extent", "12.0", "--n_snaps", "12"]),
        ("flag_focus", ["--mode", "axi", "--nr", str(nr_flag_axi), "--gamma_w", "1.5",
                        "--eta", str(focus_case["eta"]), "--beta", str(focus_case["beta"]),
                        "--ps_ratio", "353", "--t_end_nd", "3.4", "--far_extent", "12.0", "--n_snaps", "16"]),
        ("flag_shield", ["--mode", "axi", "--nr", str(nr_flag_axi), "--gamma_w", "1.5",
                         "--eta", str(shield_case["eta"]), "--beta", str(shield_case["beta"]),
                         "--ps_ratio", "353", "--t_end_nd", "4.0", "--far_extent", "12.0", "--n_snaps", "16"]),
        ("flag_backfire", ["--mode", "axi", "--nr", str(nr_flag_axi), "--gamma_w", "1.5",
                           "--eta", str(backfire_case["eta"]), "--beta", str(backfire_case["beta"]),
                           "--ps_ratio", "353", "--t_end_nd", "4.5", "--far_extent", "12.0", "--n_snaps", "18"]),
        ("flag_curt_aligned", ["--mode", "curtain", "--curtain_type", "aligned", "--nr", str(nr_flag_curt),
                               "--gamma_w", "1.5", "--eta", "1.0", "--beta", "2.6", "--lambda_y", str(best_ly),
                               "--ps_ratio", "353", "--t_end_nd", f"{curt_t_end:.1f}", "--far_extent", "20.0", "--n_snaps", "14"]),
        ("flag_curt_staggered", ["--mode", "curtain", "--curtain_type", "staggered", "--nr", str(nr_flag_curt),
                                 "--gamma_w", "1.5", "--eta", "1.0", "--beta", "2.6", "--lambda_y", str(best_ly),
                                 "--ps_ratio", "353", "--t_end_nd", f"{curt_t_end:.1f}", "--far_extent", "20.0", "--n_snaps", "14"]),
    ]

    meta = {
        "focus_case": focus_case,
        "shield_case": shield_case,
        "backfire_case": backfire_case,
        "curtain_ly": best_ly,
        "curtain_ratio": best_ratio,
        "curtain_t_end": curt_t_end,
        "nr_flag_axi": nr_flag_axi,
        "nr_flag_curt": nr_flag_curt,
        "summaries": {},
    }
    for name, args in jobs:
        meta["summaries"][name] = run_flag(name, args, os.path.join(FLAG_DIR, name))
    with open(os.path.join(FLAG_DIR, "flagships_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved data/flagships/flagships_meta.json")


if __name__ == "__main__":
    import numpy as np
    main()
