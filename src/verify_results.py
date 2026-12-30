"""Quality-assurance checker for Campaigns A, B, C outputs."""
import glob
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


def check_campaign(name):
    path = os.path.join(DATA_DIR, f"{name}_results.json")
    if not os.path.exists(path):
        print(f"[{name}] NOT FOUND yet")
        return
    with open(path) as f:
        res = json.load(f)
    print(f"\n=== QA Check: {name} ({len(res)} runs) ===")
    bad = 0
    for k, s in sorted(res.items()):
        pw = s["pw_max_global_ps"]
        if not np.isfinite(pw) or pw <= 0:
            print(f"  [NAN/BAD] {k}: pw={pw}")
            bad += 1
            continue
        t_pk = s["pw_max_t_nd"]
        # Read actual t_end from time_series.csv
        ts_path = os.path.join(DATA_DIR, name, k, "time_series.csv")
        t_end = None
        if os.path.exists(ts_path):
            with open(ts_path) as tf:
                last = [ln for ln in tf if ln.strip()][-1]
                t_end = float(last.split(",")[0])
        if t_end and t_pk > 0.93 * t_end:
            print(f"  [LATE PEAK] {k}: t_pk={t_pk:.3f} / t_end={t_end:.3f} (pw={pw:.3f})")
            bad += 1
        if s["eta"] > 0 and t_end and s["t_c1_nd"] > 0.95 * t_end:
            print(f"  [LATE TC1] {k}: tc1={s['t_c1_nd']:.3f} / t_end={t_end:.3f}")
            bad += 1
        if t_end and s["t_c2_nd"] > 0.95 * t_end:
            print(f"  [LATE TC2] {k}: tc2={s['t_c2_nd']:.3f} / t_end={t_end:.3f}")
            bad += 1
    if bad == 0:
        print(f"  ALL {len(res)} RUNS PASSED QA!")
    else:
        print(f"  {bad} flagged run(s) above.")


if __name__ == "__main__":
    for c in ["campaign_a", "campaign_b", "campaign_c"]:
        check_campaign(c)
