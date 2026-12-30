"""Three-regime analytical Wave-Collapse Synchronization Theory and reduced-order modelling.

Quantifies the three dynamical regimes discovered in shock-induced collapse of near-wall
tandem cavitation bubbles:
  - Regime I   (Primary Cascade Focusing, Theta <= 1.15): Bubble 1's blast wave arrives
               synchronously during Bubble 2's final inertial collapse, amplifying A_1 > 1.
  - Regime II  (Optimal Acoustic Shielding Window, 1.2 <= eta <= 1.6): Desynchronised
               Bubble 1 casts a pressure-release shadow (A_1 < 1) without destructive
               secondary rebound-collapse backfire (A < 1).
  - Regime III (Giant-Bubble Shielding Backfire, eta >= 1.65): Primary collapse is strongly
               shielded (A_1 < 1), yet Bubble 1's ~eta^3 collapse energy triggers a violent
               delayed secondary wall collapse (A >> 1).
"""
import json
import os
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

GAMMA1 = 6.68
PINF1 = 4.05e8
RHO1_0 = 1000.0
P0 = 1.0e5
C0 = np.sqrt(GAMMA1 * (P0 + PINF1) / RHO1_0)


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


def compute_sync_number(eta, beta, gamma_w, ps_ratio, tau_c_free_coeff=0.98):
    """Wave-Collapse Synchronization Number Theta:
    Theta = (t_{b,1->2} - t_{arr,2}) / tau_{c,2}^{(0)}
          = (tau_{c,1} + d/c_{1,s} - d/u_sh) / tau_{c,2}^{(0)}
    """
    ps = ps_ratio * P0
    rho_s, u_s, u_sh, c_s, p_ref = exact_rh(ps)
    u_char = np.sqrt(ps / RHO1_0)
    tau_tr = u_char / u_sh
    tau_c1 = eta * (tau_c_free_coeff + tau_tr)
    tau_c2 = tau_c_free_coeff + tau_tr
    dt_wave = beta * (u_char / c_s - u_char / u_sh)
    theta = (tau_c1 + dt_wave) / tau_c2
    return float(theta), float(tau_c1), float(tau_c2)


def extract_primary_wall_peak(ts_path, t_c2_nd, gamma_w, ps_ratio):
    """Extract the primary-collapse wall pressure peak p_{w,max}^{(1)} occurring near
    t_c2* + gamma_w*(u_char/c_s), before Bubble 1's delayed secondary collapse."""
    ts = np.genfromtxt(ts_path, delimiter=",", names=True)
    ps = ps_ratio * P0
    _, _, u_sh, c_s, _ = exact_rh(ps)
    u_char = np.sqrt(ps / RHO1_0)
    t_ac = gamma_w * (u_char / c_s)
    t = ts["t_nd"]
    pw = ts["pw_ctr_ps"]
    # Window tightly around primary collapse arrival at wall
    lo = max(0.0, t_c2_nd - 0.15)
    hi = t_c2_nd + max(0.28, 2.2 * t_ac)
    mask = (t >= lo) & (t <= hi)
    if not np.any(mask):
        return float(pw.max()), float(t[np.argmax(pw)])
    pw_win = pw[mask]
    t_win = t[mask]
    idx = int(np.argmax(pw_win))
    return float(pw_win[idx]), float(t_win[idx])


def model_A1(params, eta, beta, theta):
    """Primary-collapse amplification A_1 = p_{w,max}^{(1)} / p_{w,max}^{(0)}.

    Solid-angle acoustic shadowing * [1 + synchronous blast boost], capturing Regime I -> II.
    """
    c_sh, c_b, nu, theta_0, sigma_t = params
    solid_angle = 1.0 - beta / np.sqrt(beta**2 + eta**2)
    phi_sh = np.clip(1.0 - c_sh * solid_angle, 0.10, 1.0)
    gate = np.exp(-((theta - theta_0) / sigma_t) ** 2)
    return phi_sh * (1.0 + c_b * (eta / beta) ** nu * gate)


def model_A2_backfire(params2, eta, beta, theta):
    """Secondary giant-bubble backfire envelope A_2 = p_{w,max}^{(2)} / p_{w,max}^{(0)}.

    Scales with Bubble 1's energy ~ eta^3, turned on smoothly above critical backfire ratio eta_bf
    and modulated by spatial focusing around beta_bf (rebound-synchronisation distance).
    """
    c_bf, eta_bf, w_eta, beta_bf, w_beta = params2
    sig_eta = 1.0 / (1.0 + np.exp(-(eta - eta_bf) / w_eta))
    focus_beta = np.exp(-((beta - beta_bf) / w_beta) ** 2)
    return c_bf * (eta ** 3) * sig_eta * (0.25 + 0.75 * focus_beta)


def mach_stem_confluence_beta(lambda_y, eta, ps_ratio=353.0):
    ps = ps_ratio * P0
    _, _, u_sh, c_s, _ = exact_rh(ps)
    theta_d = np.arctan(c_s / u_sh)
    half_gap = np.maximum(0.5 * lambda_y - 0.5 * eta, 0.2)
    return float(half_gap / np.tan(theta_d))


def classify_regime(A1, A_glob):
    """Assign physical regime:
      'focusing'  : A1 >= 1.0 (Regime I: primary cascade focusing)
      'shielding' : A1 < 1.0 and A_glob < 1.0 (Regime II: true optimal shielding)
      'backfire'  : A1 < 1.0 and A_glob >= 1.0 (Regime III: giant-bubble shielding backfire)
    """
    if A1 >= 1.0:
        return "focusing"
    elif A_glob < 1.0:
        return "shielding"
    else:
        return "backfire"


def main():
    with open(os.path.join(DATA_DIR, "campaign_a_results.json")) as f:
        res_a = json.load(f)
    with open(os.path.join(DATA_DIR, "campaign_b_results.json")) as f:
        res_b = json.load(f)
    res_c = {}
    c_path = os.path.join(DATA_DIR, "campaign_c_results.json")
    if os.path.exists(c_path):
        with open(c_path) as f:
            res_c = json.load(f)

    base_gw15 = res_b.get("ref_single_gw1.50_ps353", res_a["single_gw1.50_ps353"])
    print(f"Same-NR Baseline (gw=1.5, ps=353): pw_max/ps={base_gw15['pw_max_global_ps']:.4f} "
          f"({base_gw15['pw_max_global_Pa']/1e6:.1f} MPa), tc2*={base_gw15['t_c2_nd']:.4f}, umax={base_gw15['umax_axis_uc']:.3f}")

    core_rows, all_b_rows = [], []
    for name, s in sorted(res_b.items()):
        if name.startswith("ref_single_"):
            continue
        gw = s["gamma_w"]
        psr = int(round(s["ps_ratio"]))
        eta = s["eta"]
        beta = s["beta"]
        ref_key = f"ref_single_gw{gw:.2f}_ps{psr}"
        base = res_b.get(ref_key, res_a.get(f"single_gw{gw:.2f}_ps{psr}", base_gw15))

        ts_path = os.path.join(DATA_DIR, "campaign_b", name, "time_series.csv")
        pw1_ps, t_pw1 = extract_primary_wall_peak(ts_path, s["t_c2_nd"], gw, psr)
        A_pw = s["pw_max_global_ps"] / base["pw_max_global_ps"]
        A_1 = pw1_ps / base["pw_max_global_ps"]
        A_Iw = s["Iw_center"] / max(base["Iw_center"], 1e-12)
        A_Ew = s["Ew_exc_int"] / max(base["Ew_exc_int"], 1e-12)
        A_umax = s["umax_axis_uc"] / max(base["umax_axis_uc"], 1e-12)
        r_dam_ratio = s["r_dam_nd"] / max(base["r_dam_nd"], 1e-6)

        theta_th, tc1_th, tc2_th = compute_sync_number(eta, beta, gw, psr, tau_c_free_coeff=0.98)
        regime = classify_regime(A_1, A_pw)
        row = {
            "name": name, "eta": eta, "beta": beta, "gamma_w": gw, "ps_ratio": psr,
            "pw_max_ps": s["pw_max_global_ps"], "pw1_ps": pw1_ps,
            "pw_max_t_nd": s["pw_max_t_nd"], "t_pw1_nd": t_pw1,
            "pw_max_MPa": s["pw_max_global_Pa"] / 1e6,
            "A_pw": float(A_pw), "A_1": float(A_1), "A_Iw": float(A_Iw),
            "A_Ew": float(A_Ew), "A_umax": float(A_umax),
            "r_dam_nd": s["r_dam_nd"], "r_dam_ratio": float(r_dam_ratio),
            "theta_th": float(theta_th), "tc1_nd": s["t_c1_nd"], "tc2_nd": s["t_c2_nd"],
            "regime": regime,
            "is_secondary_peak": bool(s["pw_max_t_nd"] > s["t_c2_nd"] + 0.45),
        }
        all_b_rows.append(row)
        if abs(gw - 1.5) < 0.01 and psr == 353:
            core_rows.append(row)

    # Fit Model A_1 (primary-collapse amplification) on core 42 runs
    etas = np.array([r["eta"] for r in core_rows])
    betas = np.array([r["beta"] for r in core_rows])
    thetas = np.array([r["theta_th"] for r in core_rows])
    A1_obs = np.array([r["A_1"] for r in core_rows])
    Ag_obs = np.array([r["A_pw"] for r in core_rows])

    opt1 = minimize(lambda p: float(np.mean((model_A1(p, etas, betas, thetas) - A1_obs) ** 2)),
                    [5.0, 2.5, 1.0, 0.95, 0.35],
                    bounds=[(0.5, 18.0), (0.1, 15.0), (0.4, 2.5), (0.3, 1.5), (0.12, 1.2)],
                    method="L-BFGS-B")
    p1 = opt1.x
    A1_pred = model_A1(p1, etas, betas, thetas)
    r2_A1 = float(1.0 - np.sum((A1_obs - A1_pred) ** 2) / max(np.sum((A1_obs - A1_obs.mean()) ** 2), 1e-12))
    rmse_A1 = float(np.sqrt(np.mean((A1_obs - A1_pred) ** 2)))
    acc_A1 = float(np.mean((A1_pred >= 1.0) == (A1_obs >= 1.0)))

    # Fit Model A_2 (secondary giant-bubble backfire envelope) so A_mod = max(A_1, A_2)
    opt2 = minimize(lambda p: float(np.mean((np.maximum(A1_pred, model_A2_backfire(p, etas, betas, thetas)) - Ag_obs) ** 2)),
                    [0.55, 1.65, 0.08, 3.8, 1.4],
                    bounds=[(0.05, 5.0), (1.2, 2.0), (0.02, 0.35), (2.2, 6.5), (0.4, 4.0)],
                    method="L-BFGS-B")
    p2 = opt2.x
    A2_pred = model_A2_backfire(p2, etas, betas, thetas)
    Ag_pred = np.maximum(A1_pred, A2_pred)
    r2_Ag = float(1.0 - np.sum((Ag_obs - Ag_pred) ** 2) / max(np.sum((Ag_obs - Ag_obs.mean()) ** 2), 1e-12))
    rmse_Ag = float(np.sqrt(np.mean((Ag_obs - Ag_pred) ** 2)))

    reg_obs = [r["regime"] for r in core_rows]
    reg_pred = [classify_regime(float(a1), float(ag)) for a1, ag in zip(A1_pred, Ag_pred)]
    reg_acc3 = float(np.mean([a == b for a, b in zip(reg_obs, reg_pred)]))
    dec_idx = [i for i, r in enumerate(core_rows) if abs(r["A_pw"] - 1.0) > 0.07]
    decisive_acc3 = float(np.mean([reg_obs[i] == reg_pred[i] for i in dec_idx])) if dec_idx else np.nan
    n_decisive = len(dec_idx)
    reg3_idx = [i for i, ro in enumerate(reg_obs) if ro == "backfire"]
    reg3_recall = float(np.mean([reg_pred[i] == "backfire" for i in reg3_idx])) if reg3_idx else np.nan
    mis_band = [abs(core_rows[i]["A_pw"] - 1.0) for i in range(len(core_rows)) if reg_obs[i] != reg_pred[i]]
    max_mis_dev = float(max(mis_band)) if mis_band else 0.0

    # Out-of-sample test on sensitivity runs (different gamma_w, ps_ratio)
    sens_rows = [r for r in all_b_rows if not (abs(r["gamma_w"] - 1.5) < 0.01 and r["ps_ratio"] == 353)]
    if sens_rows:
        se, sb, st = np.array([r["eta"] for r in sens_rows]), np.array([r["beta"] for r in sens_rows]), np.array([r["theta_th"] for r in sens_rows])
        sA1_o, sAg_o = np.array([r["A_1"] for r in sens_rows]), np.array([r["A_pw"] for r in sens_rows])
        sA1_p = model_A1(p1, se, sb, st)
        sAg_p = np.maximum(sA1_p, model_A2_backfire(p2, se, sb, st))
        oos_rmse_A1 = float(np.sqrt(np.mean((sA1_o - sA1_p) ** 2)))
        oos_rmse_Ag = float(np.sqrt(np.mean((sAg_o - sAg_p) ** 2)))
        oos_acc_A1 = float(np.mean((sA1_p >= 1.0) == (sA1_o >= 1.0)))
        oos_reg_acc3 = float(np.mean([classify_regime(float(a1), float(ag)) == r["regime"]
                                      for a1, ag, r in zip(sA1_p, sAg_p, sens_rows)]))
    else:
        oos_rmse_A1, oos_rmse_Ag, oos_acc_A1, oos_reg_acc3 = np.nan, np.nan, np.nan, np.nan

    # Parsimonious 7-parameter model: fix theta_0=1.0, nu=2.0 (spherical r^-2 spreading), w_eta=0.06
    def fit_pars(e_tr, b_tr, t_tr, a1_tr, ag_tr):
        def _m1(p, ee, bb, tt):
            return model_A1([p[0], p[1], 2.0, 1.0, p[2]], ee, bb, tt)
        o1p = minimize(lambda p: float(np.mean((_m1(p, e_tr, b_tr, t_tr) - a1_tr) ** 2)),
                       [4.2, 9.5, 0.28], bounds=[(0.5, 12.0), (0.5, 30.0), (0.10, 0.80)], method="L-BFGS-B")
        p1x = o1p.x
        a1x = _m1(p1x, e_tr, b_tr, t_tr)
        def _m2(p, ee, bb, tt):
            return model_A2_backfire([p[0], p[1], 0.06, p[2], p[3]], ee, bb, tt)
        o2p = minimize(lambda p: float(np.mean((np.maximum(a1x, _m2(p, e_tr, b_tr, t_tr)) - ag_tr) ** 2)),
                       [0.75, 1.62, 3.85, 0.55], bounds=[(0.05, 5.0), (1.3, 1.9), (2.5, 5.5), (0.3, 2.5)], method="L-BFGS-B")
        return p1x, o2p.x

    p1p, p2p = fit_pars(etas, betas, thetas, A1_obs, Ag_obs)
    p1p_full = [float(p1p[0]), float(p1p[1]), 2.0, 1.0, float(p1p[2])]
    p2p_full = [float(p2p[0]), float(p2p[1]), 0.06, float(p2p[2]), float(p2p[3])]
    A1_pars = model_A1(p1p_full, etas, betas, thetas)
    Ag_pars = np.maximum(A1_pars, model_A2_backfire(p2p_full, etas, betas, thetas))
    r2_A1_p = float(1.0 - np.sum((A1_obs - A1_pars) ** 2) / max(np.sum((A1_obs - A1_obs.mean()) ** 2), 1e-12))
    rmse_A1_p = float(np.sqrt(np.mean((A1_obs - A1_pars) ** 2)))
    r2_Ag_p = float(1.0 - np.sum((Ag_obs - Ag_pars) ** 2) / max(np.sum((Ag_obs - Ag_obs.mean()) ** 2), 1e-12))
    rmse_Ag_p = float(np.sqrt(np.mean((Ag_obs - Ag_pars) ** 2)))
    reg_pars = [classify_regime(float(a1), float(ag)) for a1, ag in zip(A1_pars, Ag_pars)]
    reg_acc3_p = float(np.mean([a == b for a, b in zip(reg_obs, reg_pars)]))
    dec_acc3_p = float(np.mean([reg_obs[i] == reg_pars[i] for i in dec_idx])) if dec_idx else np.nan
    if sens_rows:
        sA1_pp = model_A1(p1p_full, se, sb, st)
        sAg_pp = np.maximum(sA1_pp, model_A2_backfire(p2p_full, se, sb, st))
        oos_rmse_Ag_p = float(np.sqrt(np.mean((sAg_o - sAg_pp) ** 2)))
        oos_acc_A1_p = float(np.mean((sA1_pp >= 1.0) == (sA1_o >= 1.0)))
        oos_reg_acc3_p = float(np.mean([classify_regime(float(a1), float(ag)) == r["regime"]
                                        for a1, ag, r in zip(sA1_pp, sAg_pp, sens_rows)]))
    else:
        oos_rmse_Ag_p, oos_acc_A1_p, oos_reg_acc3_p = np.nan, np.nan, np.nan

    # AICc comparison (global A_mod)
    n_c = len(core_rows)
    def calc_aicc(y_obs, y_pred, k):
        rss = float(np.sum((y_obs - y_pred) ** 2))
        aic = n_c * np.log(max(rss / n_c, 1e-12)) + 2.0 * k
        return float(aic + (2.0 * k * (k + 1.0)) / max(n_c - k - 1.0, 1.0))

    aicc_full = calc_aicc(Ag_obs, Ag_pred, 10)
    aicc_pars = calc_aicc(Ag_obs, Ag_pars, 7)

    # Stratified 6-fold cross-validation (keeps Regime I, II, III balanced in every fold)
    n_folds = 6
    folds = [[] for _ in range(n_folds)]
    rng = np.random.default_rng(42)
    for reg_key in ("focusing", "shielding", "backfire"):
        idxs = [i for i, r in enumerate(core_rows) if r["regime"] == reg_key]
        rng.shuffle(idxs)
        for m, ii in enumerate(idxs):
            folds[m % n_folds].append(ii)
    cv_full = np.zeros(n_c)
    cv_pars = np.zeros(n_c)
    for fi in folds:
        te = np.array(sorted(fi), dtype=int)
        tr = np.setdiff1d(np.arange(n_c), te)
        o1f = minimize(lambda p: float(np.mean((model_A1(p, etas[tr], betas[tr], thetas[tr]) - A1_obs[tr]) ** 2)),
                       [4.0, 12.0, 2.2, 0.92, 0.30],
                       bounds=[(0.5, 18.0), (0.1, 15.0), (0.4, 2.5), (0.3, 1.5), (0.12, 1.2)], method="L-BFGS-B")
        a1tr = model_A1(o1f.x, etas[tr], betas[tr], thetas[tr])
        o2f = minimize(lambda p: float(np.mean((np.maximum(a1tr, model_A2_backfire(p, etas[tr], betas[tr], thetas[tr])) - Ag_obs[tr]) ** 2)),
                       [0.55, 1.65, 0.08, 3.8, 1.4],
                       bounds=[(0.05, 5.0), (1.2, 2.0), (0.02, 0.35), (2.2, 6.5), (0.4, 4.0)], method="L-BFGS-B")
        cv_full[te] = np.maximum(model_A1(o1f.x, etas[te], betas[te], thetas[te]),
                                 model_A2_backfire(o2f.x, etas[te], betas[te], thetas[te]))
        pp1, pp2 = fit_pars(etas[tr], betas[tr], thetas[tr], A1_obs[tr], Ag_obs[tr])
        cv_pars[te] = np.maximum(model_A1([pp1[0], pp1[1], 2.0, 1.0, pp1[2]], etas[te], betas[te], thetas[te]),
                                 model_A2_backfire([pp2[0], pp2[1], 0.06, pp2[2], pp2[3]], etas[te], betas[te], thetas[te]))

    ss_tot = float(np.sum((Ag_obs - Ag_obs.mean()) ** 2))
    cv_r2_full = float(1.0 - np.sum((Ag_obs - cv_full) ** 2) / max(ss_tot, 1e-12))
    cv_rmse_full = float(np.sqrt(np.mean((Ag_obs - cv_full) ** 2)))
    cv_r2_pars = float(1.0 - np.sum((Ag_obs - cv_pars) ** 2) / max(ss_tot, 1e-12))
    cv_rmse_pars = float(np.sqrt(np.mean((Ag_obs - cv_pars) ** 2)))

    # Regime counts
    counts = {k: sum(1 for r in core_rows if r["regime"] == k) for k in ("focusing", "shielding", "backfire")}
    print(f"\n=== Core {len(core_rows)} Axisymmetric Tandem Runs: Regime Counts ===")
    print(f"  Regime I   (Focusing,  A1>=1):        {counts['focusing']}")
    print(f"  Regime II  (Shielding, A1<1 & A<1):   {counts['shielding']}")
    print(f"  Regime III (Backfire,  A1<1 & A>=1):  {counts['backfire']}")
    print(f"  A_1 range: [{A1_obs.min():.3f}, {A1_obs.max():.3f}] | A_global range: [{Ag_obs.min():.3f}, {Ag_obs.max():.3f}]")
    print(f"\n=== Full 10-Parameter Model ===")
    print(f"  p1: c_sh={p1[0]:.3f}, c_b={p1[1]:.3f}, nu={p1[2]:.3f}, theta_0={p1[3]:.3f}, sigma_t={p1[4]:.3f}")
    print(f"  p2: c_bf={p2[0]:.3f}, eta_bf={p2[1]:.3f}, w_eta={p2[2]:.3f}, beta_bf={p2[3]:.3f}, w_beta={p2[4]:.3f}")
    print(f"  R^2(A1)={r2_A1:.4f} (RMSE={rmse_A1:.4f}) | R^2(Ag)={r2_Ag:.4f} (RMSE={rmse_Ag:.4f})")
    print(f"  Strict acc={100*reg_acc3:.1f}%, decisive (|A-1|>0.07, n={n_decisive})={100*decisive_acc3:.1f}%, RegIII recall={100*reg3_recall:.1f}%, max mis dev={max_mis_dev:.3f}")
    print(f"  AICc={aicc_full:.2f} | Stratified 6-fold CV: CV-R^2={cv_r2_full:.4f}, CV-RMSE={cv_rmse_full:.4f}")
    print(f"  OOS ({len(sens_rows)} runs): RMSE_A1={oos_rmse_A1:.4f}, RMSE_Ag={oos_rmse_Ag:.4f}, A1 acc={100*oos_acc_A1:.1f}%, 3-reg acc={100*oos_reg_acc3:.1f}%")
    print(f"\n=== Parsimonious 7-Parameter Model (theta_0=1.0, nu=2.0, w_eta=0.06) ===")
    print(f"  p1: c_sh={p1p[0]:.3f}, c_b={p1p[1]:.3f}, sigma_t={p1p[2]:.3f}")
    print(f"  p2: c_bf={p2p[0]:.3f}, eta_bf={p2p[1]:.3f}, beta_bf={p2p[2]:.3f}, w_beta={p2p[3]:.3f}")
    print(f"  R^2(A1)={r2_A1_p:.4f} (RMSE={rmse_A1_p:.4f}) | R^2(Ag)={r2_Ag_p:.4f} (RMSE={rmse_Ag_p:.4f})")
    print(f"  Strict acc={100*reg_acc3_p:.1f}%, decisive={100*dec_acc3_p:.1f}%, AICc={aicc_pars:.2f}")
    print(f"  Stratified 6-fold CV: CV-R^2={cv_r2_pars:.4f}, CV-RMSE={cv_rmse_pars:.4f} | OOS A1 acc={100*oos_acc_A1_p:.1f}%, 3-reg acc={100*oos_reg_acc3_p:.1f}%, RMSE_Ag={oos_rmse_Ag_p:.4f}")

    # Key extrema
    focus_best = max(core_rows, key=lambda r: r["A_1"])
    shield_best = min([r for r in core_rows if r["regime"] == "shielding"] or core_rows, key=lambda r: r["A_pw"])
    backfire_best = max([r for r in core_rows if r["regime"] == "backfire"] or core_rows, key=lambda r: r["A_pw"])
    print("\nKey Extrema:")
    print(f"  Max Focusing : {focus_best['name']} | A1={focus_best['A_1']:.3f}, A={focus_best['A_pw']:.3f}, Ew={focus_best['A_Ew']:.3f}, r_dam={focus_best['r_dam_nd']:.2f}")
    print(f"  Best Shield  : {shield_best['name']} | A1={shield_best['A_1']:.3f}, A={shield_best['A_pw']:.3f}, Ew={shield_best['A_Ew']:.3f}, r_dam={shield_best['r_dam_nd']:.2f}")
    print(f"  Max Backfire : {backfire_best['name']} | A1={backfire_best['A_1']:.3f}, A={backfire_best['A_pw']:.3f}, Ew={backfire_best['A_Ew']:.3f}, r_dam={backfire_best['r_dam_nd']:.2f}")

    # Curtain analysis
    curt_rows = []
    for name, s in sorted(res_c.items()):
        ct = s["curtain_type"]
        if ct == "single":
            continue
        ly = s["lambda_y"]
        eta = s["eta"]
        base_key = f"curt_single_ly{ly:.1f}_eta0.0"
        if base_key in res_c:
            base = res_c[base_key]
        else:
            cands = [(abs(v["lambda_y"] - ly), v) for k, v in res_c.items() if v["curtain_type"] == "single"]
            base = min(cands, key=lambda x: x[0])[1]
        curt_rows.append({
            "name": name, "curtain_type": ct, "lambda_y": ly, "eta": eta, "beta": s["beta"],
            "A_pw": float(s["pw_max_global_ps"] / base["pw_max_global_ps"]),
            "A_Iw": float(s["Iw_int"] / max(base["Iw_int"], 1e-12)),
            "A_Ew": float(s["Ew_exc_int"] / max(base["Ew_exc_int"], 1e-12)),
            "pw_max_MPa": float(s["pw_max_global_Pa"] / 1e6),
            "beta_MS_est": mach_stem_confluence_beta(ly, eta),
        })
    if curt_rows:
        print("\n=== Curtain Aligned vs Staggered Summary ===")
        for r in curt_rows:
            print(f"  {r['name']:30s} | A_pw={r['A_pw']:.3f} | A_Ew={r['A_Ew']:.3f} | pw={r['pw_max_MPa']:.1f} MPa | bMS={r['beta_MS_est']:.2f}")

    out = {
        "baseline_gw15": base_gw15,
        "core_rows": core_rows,
        "all_b_rows": all_b_rows,
        "sens_rows": sens_rows,
        "regime_counts": counts,
        "extrema": {"focus": focus_best, "shield": shield_best, "backfire": backfire_best},
        "fit_params_A1": {"c_sh": float(p1[0]), "c_b": float(p1[1]), "nu": float(p1[2]), "theta_0": float(p1[3]), "sigma_t": float(p1[4])},
        "fit_params_A2": {"c_bf": float(p2[0]), "eta_bf": float(p2[1]), "w_eta": float(p2[2]), "beta_bf": float(p2[3]), "w_beta": float(p2[4])},
        "pars_params_A1": {"c_sh": float(p1p[0]), "c_b": float(p1p[1]), "nu": 2.0, "theta_0": 1.0, "sigma_t": float(p1p[2])},
        "pars_params_A2": {"c_bf": float(p2p[0]), "eta_bf": float(p2p[1]), "w_eta": 0.06, "beta_bf": float(p2p[2]), "w_beta": float(p2p[3])},
        "fit_metrics": {
            "r2_A1": r2_A1, "rmse_A1": rmse_A1, "acc_A1": acc_A1,
            "r2_Ag": r2_Ag, "rmse_Ag": rmse_Ag, "reg_acc3": reg_acc3,
            "decisive_acc3": decisive_acc3, "n_decisive": n_decisive,
            "reg3_recall": reg3_recall, "max_mis_dev": max_mis_dev,
            "aicc_full": aicc_full, "cv_r2_full": cv_r2_full, "cv_rmse_full": cv_rmse_full,
            "oos_rmse_A1": oos_rmse_A1, "oos_rmse_Ag": oos_rmse_Ag,
            "oos_acc_A1": oos_acc_A1, "oos_reg_acc3": oos_reg_acc3,
            "r2_A1_pars": r2_A1_p, "rmse_A1_pars": rmse_A1_p,
            "r2_Ag_pars": r2_Ag_p, "rmse_Ag_pars": rmse_Ag_p,
            "reg_acc3_pars": reg_acc3_p, "decisive_acc3_pars": dec_acc3_p,
            "aicc_pars": aicc_pars, "cv_r2_pars": cv_r2_pars, "cv_rmse_pars": cv_rmse_pars,
            "oos_rmse_Ag_pars": oos_rmse_Ag_p, "oos_acc_A1_pars": oos_acc_A1_p, "oos_reg_acc3_pars": oos_reg_acc3_p,
        },
        "curtain_rows": curt_rows,
    }
    with open(os.path.join(DATA_DIR, "theory_analysis.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved data/theory_analysis.json")


if __name__ == "__main__":
    main()
