"""Generate publication-grade LaTeX longtable/booktabs tables for Supplementary Material.

Reads strictly from the verified JSON outputs in data/:
  - data/validation/validation_report.json
  - data/campaign_a_results.json
  - data/campaign_b_results.json
  - data/campaign_c_results.json
  - data/gamma2_sensitivity.json
  - data/flagships/flagships_meta.json

Optionally enriches Campaign B rows with wave-collapse synchronisation numbers (Theta),
primary/global amplification factors (A_1, A), and regime classifications from
data/theory_analysis.json if present, and reads V_max from each run's time_series.csv
when available. Gracefully includes optional datasets if present:
  - data/validation/curtain_grid_convergence.json
  - data/curtain_beta2_results.json

Outputs:
  - manuscript/supp_tables.tex
"""
import csv
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_TEX = os.path.join(ROOT, "manuscript", "supp_tables.tex")


def tex_esc(s):
    """Escape LaTeX special characters in plain-text identifiers."""
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def fmt_num(val, decimals=3, dash="--"):
    if val is None:
        return dash
    try:
        x = float(val)
    except (TypeError, ValueError):
        return dash
    if not math.isfinite(x):
        return dash
    return f"{x:.{decimals}f}"


def fmt_sci(val, digits=2):
    if val is None:
        return "--"
    try:
        x = float(val)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(x):
        return "--"
    exp = int(math.floor(math.log10(abs(x)))) if x != 0 else 0
    mant = x / (10.0**exp)
    return rf"${mant:.{digits}f}\times 10^{{{exp}}}$"


def read_vmax(ts_path):
    """Return max(V_tot) from a run's time_series.csv, or None if unavailable."""
    if not os.path.exists(ts_path):
        return None
    vmax = -math.inf
    with open(ts_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                v = float(row["V_tot"])
                if math.isfinite(v) and v > vmax:
                    vmax = v
            except (KeyError, ValueError):
                continue
    return vmax if math.isfinite(vmax) else None


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def regime_label(reg):
    mapping = {
        "focusing": "I (Focus)",
        "shielding": "II (Shield)",
        "backfire": "III (Backfire)",
    }
    return mapping.get(str(reg), str(reg))


def write_validation_tables(lines, val):
    # Table S1: Benchmarks B1–B3
    lines.extend([
        r"\subsection{Verification benchmarks (B1--B3)}",
        r"",
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        r"\caption{Summary of one-dimensional and free-field verification benchmarks ($p_0 = 1.0\times 10^5\,$Pa, $\gamma_1 = 6.68$, $p_{\infty,1} = 4.05\times 10^8\,$Pa).}",
        r"\label{tab:s1_benchmarks}",
        r"\begin{tabular}{@{}l l r l@{}}",
        r"\toprule",
        r"Benchmark & Metric & Value & Reference / Notes \\",
        r"\midrule",
        rf"B1: 1D Abgrall contact & $\max|p - p_0|/p_0$ & {fmt_sci(val.get('b1_contact_p_err'))} & Equilibrium (exact: $0$) \\",
        rf"B2: 1D shock reflection & Rel.\ error in $p_{{\mathrm{{ref}}}}$ & {fmt_sci(val.get('b2_shock_p_err'))} & $p_{{\mathrm{{ref}}}}={fmt_num(val.get('b2_p_ref_exact_MPa'), 2)}\,$MPa \\",
        rf"B2: Post-shock state & $u_{{\mathrm{{sh}}}}$ / $u_s$ / $c_s$ ($\mathrm{{m\,s^{{-1}}}}$) & {fmt_num(val.get('b2_u_sh_exact_ms'), 2)} / {fmt_num(val.get('b2_u_s_exact_ms'), 2)} / {fmt_num(val.get('b2_c_s_exact_ms'), 2)} & $\rho_s={fmt_num(val.get('b2_rho_s_exact'), 2)}\,\mathrm{{kg\,m^{{-3}}}}$ \\",
        rf"B3: Free-field Rayleigh & $t_{{c,\mathrm{{DNS}}}}^*$ / $t_{{c,\mathrm{{KM}}}}^*$ & {fmt_num(val.get('b3_tc_dns'), 4)} / {fmt_num(val.get('b3_tc_km'), 4)} & Raw diff.\ ${fmt_num(val.get('b3_tc_err_pct'), 2)}\%$ \\",
        rf"B3: Minimum radius & $R_{{\min,\mathrm{{DNS}}}}$ / $R_{{\min,\mathrm{{KM}}}}$ & {fmt_num(val.get('b3_R_min_dns'), 4)} / {fmt_num(val.get('b3_R_min_km'), 4)} & $12R_0$ outer boundary \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"",
    ])

    # Table S2: Grid convergence (B4)
    lines.extend([
        r"\subsection{Axisymmetric grid-convergence study (B4)}",
        r"",
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Axisymmetric grid-convergence results from \texttt{validation\_report.json} ($p_s/p_0 = 353$, $\gamma_w = 1.50$). Non-uniform Richardson extrapolation follows Celik et al.\ (2008).}",
        r"\label{tab:s2_grid}",
        r"\begin{tabular}{@{}l r c r r r r r r@{}}",
        r"\toprule",
        r"Case & $N_R$ & Grid & $p_{w,\max}/p_s$ & $t_{c,2}^*$ & $\mathcal{I}_{w,\mathrm{ctr}}$ & $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{int}}$ & $u_{\max}/u_c$ & $V_{\max}$ \\",
        r"\midrule",
    ])
    for r in val.get("b4_grid_single", []):
        vmax = read_vmax(os.path.join(DATA_DIR, "validation", f"b4_grid_single_nr{r['nr']}", "time_series.csv"))
        lines.append(
            f"Single ($\\eta=0$) & {r['nr']} & ${r['nx']}\\times{r['ny']}$ & "
            f"{fmt_num(r['pw_max_global_ps'], 3)} & {fmt_num(r['t_c2_nd'], 4)} & "
            f"{fmt_num(r['Iw_center'], 1)} & {fmt_num(r['Ew_exc_int'], 4)} & "
            f"{fmt_num(r['umax_axis_uc'], 3)} & {fmt_num(vmax, 5)} \\\\"
        )
    rs = val.get("b4_richardson", {}).get("t_c2_nd", {})
    if rs:
        lines.append(
            f"Single GCI ($48,64,96$) & -- & -- & -- & "
            f"{fmt_num(rs.get('gci_pct'), 2)}\\% & -- & -- & -- & "
            f"$p={fmt_num(rs.get('p'), 2)}$ \\\\"
        )
    lines.append(r"\midrule")
    for r in val.get("b4_grid_tandem", []):
        vmax = read_vmax(os.path.join(DATA_DIR, "validation", f"b4_grid_tandem_nr{r['nr']}", "time_series.csv"))
        lines.append(
            f"Tandem ($\\eta={fmt_num(r['eta'], 1)},\\beta={fmt_num(r['beta'], 1)}$) & {r['nr']} & ${r['nx']}\\times{r['ny']}$ & "
            f"{fmt_num(r['pw_max_global_ps'], 3)} & {fmt_num(r['t_c2_nd'], 4)} & "
            f"{fmt_num(r['Iw_center'], 1)} & {fmt_num(r['Ew_exc_int'], 4)} & "
            f"{fmt_num(r['umax_axis_uc'], 3)} & {fmt_num(vmax, 5)} \\\\"
        )
    rt = val.get("b4_tandem_richardson", {})
    rtc = rt.get("t_c2_nd", {})
    rew = rt.get("Ew_exc_int", {})
    if rtc:
        lines.append(
            f"Tandem GCI ($32,48,64$) & -- & -- & -- & "
            f"{fmt_num(rtc.get('gci_pct'), 2)}\\% & -- & "
            f"{fmt_num(rew.get('gci_pct'), 2)}\\% & -- & "
            f"$p={fmt_num(rtc.get('p'), 2)}$ \\\\"
        )
    amp = val.get("b4_amplification_convergence", {})
    if amp:
        lines.append(r"\midrule")
        lines.append(
            r"\multicolumn{9}{@{}l@{}}{Same-resolution amplification ratio $\mathcal{A}$: "
            + f"$N_R=32$: {fmt_num(amp.get('nr32'), 3)}; "
            + f"$N_R=48$: {fmt_num(amp.get('nr48'), 3)}; "
            + f"$N_R=64$: {fmt_num(amp.get('nr64'), 3)}.}} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"",
    ])


def write_campaign_a_table(lines, camp_a):
    rows = sorted(camp_a.items(), key=lambda kv: (kv[1]["ps_ratio"], kv[1]["gamma_w"]))
    lines.extend([
        r"\subsection{Campaign A: single-bubble baselines ($N_R = 48$)}",
        r"",
        r"{\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{longtable}{@{}l r r r r r r r r@{}}",
        r"\caption{Complete Campaign A single-bubble axisymmetric baseline dataset ($n=" + str(len(rows)) + r"$ runs, $N_R = 48$).} \label{tab:s3_camp_a} \\",
        r"\toprule",
        r"Run ID & $\Pi_s$ & $\gamma_w$ & $p_{w,\max}/p_s$ & MPa & $t_{c,2}^*$ & $\mathcal{I}_{w,\mathrm{ctr}}$ & $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{int}}$ & $r_{\mathrm{dam}}/R_2$ \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{9}{@{}l@{}}{\small\textit{Table \ref{tab:s3_camp_a} continued.}} \\",
        r"\toprule",
        r"Run ID & $\Pi_s$ & $\gamma_w$ & $p_{w,\max}/p_s$ & MPa & $t_{c,2}^*$ & $\mathcal{I}_{w,\mathrm{ctr}}$ & $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{int}}$ & $r_{\mathrm{dam}}/R_2$ \\",
        r"\midrule",
        r"\endhead",
        r"\midrule \multicolumn{9}{r@{}}{\small\textit{Continued on next page}} \\ \endfoot",
        r"\bottomrule \endlastfoot",
    ])
    for name, r in rows:
        mpa = r["pw_max_global_Pa"] / 1e6
        lines.append(
            f"\\texttt{{{tex_esc(name)}}} & {int(round(r['ps_ratio']))} & {fmt_num(r['gamma_w'], 2)} & "
            f"{fmt_num(r['pw_max_global_ps'], 3)} & {fmt_num(mpa, 1)} & "
            f"{fmt_num(r['t_c2_nd'], 4)} & {fmt_num(r['Iw_center'], 1)} & "
            f"{fmt_num(r['Ew_exc_int'], 4)} & {fmt_num(r['r_dam_nd'], 2)} \\\\"
        )
    lines.extend([r"\end{longtable}", r"}", r""])


def write_campaign_b_tables(lines, camp_b, theory):
    refs = sorted(
        [(k, v) for k, v in camp_b.items() if k.startswith("ref_")],
        key=lambda kv: (kv[1]["ps_ratio"], kv[1]["gamma_w"]),
    )
    # Table S4: matching N_R=32 single-bubble refs
    lines.extend([
        r"\subsection{Campaign B: matching single-bubble references ($N_R = 32$)}",
        r"",
        r"{\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{longtable}{@{}l r r r r r r r r@{}}",
        r"\caption{Same-resolution ($N_R = 32$) single-bubble baselines used to normalise Campaign B amplification factors ($n=" + str(len(refs)) + r"$ runs).} \label{tab:s4_camp_b_refs} \\",
        r"\toprule",
        r"Run ID & $\Pi_s$ & $\gamma_w$ & $p_{w,\max}/p_s$ & MPa & $t_{c,2}^*$ & $\mathcal{I}_{w,\mathrm{ctr}}$ & $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{int}}$ & $r_{\mathrm{dam}}/R_2$ \\",
        r"\midrule",
        r"\endfirsthead",
        r"\bottomrule \endlastfoot",
    ])
    for name, r in refs:
        mpa = r["pw_max_global_Pa"] / 1e6
        lines.append(
            f"\\texttt{{{tex_esc(name)}}} & {int(round(r['ps_ratio']))} & {fmt_num(r['gamma_w'], 2)} & "
            f"{fmt_num(r['pw_max_global_ps'], 3)} & {fmt_num(mpa, 1)} & "
            f"{fmt_num(r['t_c2_nd'], 4)} & {fmt_num(r['Iw_center'], 1)} & "
            f"{fmt_num(r['Ew_exc_int'], 4)} & {fmt_num(r['r_dam_nd'], 2)} \\\\"
        )
    lines.extend([r"\end{longtable}", r"}", r""])

    # Build lookup from theory_analysis.json if available
    th_map = {}
    if theory:
        for row in theory.get("core_rows", []) + theory.get("sens_rows", []):
            th_map[row["name"]] = row

    ref_lookup = {(int(round(v["ps_ratio"])), round(v["gamma_w"], 2)): v for _, v in refs}

    core = []
    sens = []
    for k, v in camp_b.items():
        if k.startswith("ref_"):
            continue
        is_core = abs(v["gamma_w"] - 1.50) < 1e-3 and abs(v["ps_ratio"] - 353.0) < 1e-1
        if is_core:
            core.append((k, v))
        else:
            sens.append((k, v))
    core.sort(key=lambda kv: (kv[1]["eta"], kv[1]["beta"]))
    sens.sort(key=lambda kv: (kv[1]["ps_ratio"], kv[1]["gamma_w"], kv[1]["eta"], kv[1]["beta"]))

    # Table S5: Campaign B Core
    lines.extend([
        r"\subsection{Campaign B: core axisymmetric tandem matrix ($N_R = 32$)}",
        r"",
        r"{\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{longtable}{@{}r r r r r r r r r r r l@{}}",
        r"\caption{Complete Campaign B core tandem matrix at $\gamma_w = 1.50$, $\Pi_s = 353$ ($n=" + str(len(core)) + r"$ runs, $N_R = 32$, including the four blind onset runs at $\eta = 1.65$).} \label{tab:s5_camp_b_core} \\",
        r"\toprule",
        r"$\eta$ & $\beta$ & $\Theta$ & $p_{w,\max}/p_s$ & MPa & $t_{c,1}^*$ & $t_{c,2}^*$ & $\mathcal{A}_1$ & $\mathcal{A}$ & $\mathcal{A}_{\mathcal{E}}$ & $r_{\mathrm{dam}}/R_2$ & Regime \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{12}{@{}l@{}}{\small\textit{Table \ref{tab:s5_camp_b_core} continued.}} \\",
        r"\toprule",
        r"$\eta$ & $\beta$ & $\Theta$ & $p_{w,\max}/p_s$ & MPa & $t_{c,1}^*$ & $t_{c,2}^*$ & $\mathcal{A}_1$ & $\mathcal{A}$ & $\mathcal{A}_{\mathcal{E}}$ & $r_{\mathrm{dam}}/R_2$ & Regime \\",
        r"\midrule",
        r"\endhead",
        r"\midrule \multicolumn{12}{r@{}}{\small\textit{Continued on next page}} \\ \endfoot",
        r"\bottomrule \endlastfoot",
    ])
    for name, r in core:
        tr = th_map.get(name, {})
        ref = ref_lookup.get((int(round(r["ps_ratio"])), round(r["gamma_w"], 2)))
        a_pw = tr.get("A_pw", r["pw_max_global_ps"] / ref["pw_max_global_ps"] if ref else None)
        a_1 = tr.get("A_1")
        a_ew = tr.get("A_Ew", r["Ew_exc_int"] / ref["Ew_exc_int"] if ref and ref["Ew_exc_int"] > 0 else None)
        theta = tr.get("theta_th")
        reg = regime_label(tr.get("regime")) if tr.get("regime") else "--"
        mpa = r["pw_max_global_Pa"] / 1e6
        lines.append(
            f"{fmt_num(r['eta'], 2)} & {fmt_num(r['beta'], 2)} & {fmt_num(theta, 3)} & "
            f"{fmt_num(r['pw_max_global_ps'], 3)} & {fmt_num(mpa, 1)} & "
            f"{fmt_num(r['t_c1_nd'], 3)} & {fmt_num(r['t_c2_nd'], 3)} & "
            f"{fmt_num(a_1, 3)} & {fmt_num(a_pw, 3)} & {fmt_num(a_ew, 3)} & "
            f"{fmt_num(r['r_dam_nd'], 2)} & {reg} \\\\"
        )
    lines.extend([r"\end{longtable}", r"}", r""])

    # Table S6: Campaign B Sensitivity (OOS)
    lines.extend([
        r"\subsection{Campaign B: out-of-sample sensitivity runs ($N_R = 32$)}",
        r"",
        r"{\scriptsize",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\begin{longtable}{@{}r r r r r r r r r r r l@{}}",
        r"\caption{Campaign B out-of-sample sensitivity runs across varied $\gamma_w \in \{1.15, 2.20\}$ and $\Pi_s \in \{150, 710\}$ ($n=" + str(len(sens)) + r"$ runs, $N_R = 32$).} \label{tab:s6_camp_b_sens} \\",
        r"\toprule",
        r"$\Pi_s$ & $\gamma_w$ & $\eta$ & $\beta$ & $\Theta$ & $p_{w,\max}/p_s$ & MPa & $t_{c,2}^*$ & $\mathcal{A}_1$ & $\mathcal{A}$ & $\mathcal{A}_{\mathcal{E}}$ & Regime \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{12}{@{}l@{}}{\small\textit{Table \ref{tab:s6_camp_b_sens} continued.}} \\",
        r"\toprule",
        r"$\Pi_s$ & $\gamma_w$ & $\eta$ & $\beta$ & $\Theta$ & $p_{w,\max}/p_s$ & MPa & $t_{c,2}^*$ & $\mathcal{A}_1$ & $\mathcal{A}$ & $\mathcal{A}_{\mathcal{E}}$ & Regime \\",
        r"\midrule",
        r"\endhead",
        r"\midrule \multicolumn{12}{r@{}}{\small\textit{Continued on next page}} \\ \endfoot",
        r"\bottomrule \endlastfoot",
    ])
    for name, r in sens:
        tr = th_map.get(name, {})
        ref = ref_lookup.get((int(round(r["ps_ratio"])), round(r["gamma_w"], 2)))
        a_pw = tr.get("A_pw", r["pw_max_global_ps"] / ref["pw_max_global_ps"] if ref else None)
        a_1 = tr.get("A_1")
        a_ew = tr.get("A_Ew", r["Ew_exc_int"] / ref["Ew_exc_int"] if ref and ref["Ew_exc_int"] > 0 else None)
        theta = tr.get("theta_th")
        reg = regime_label(tr.get("regime")) if tr.get("regime") else "--"
        mpa = r["pw_max_global_Pa"] / 1e6
        lines.append(
            f"{int(round(r['ps_ratio']))} & {fmt_num(r['gamma_w'], 2)} & "
            f"{fmt_num(r['eta'], 2)} & {fmt_num(r['beta'], 2)} & {fmt_num(theta, 3)} & "
            f"{fmt_num(r['pw_max_global_ps'], 3)} & {fmt_num(mpa, 1)} & "
            f"{fmt_num(r['t_c2_nd'], 3)} & {fmt_num(a_1, 3)} & {fmt_num(a_pw, 3)} & "
            f"{fmt_num(a_ew, 3)} & {reg} \\\\"
        )
    lines.extend([r"\end{longtable}", r"}", r""])


def write_gamma2_table(lines, g2_data):
    groups = [
        ("I (1.00, 2.40)", sorted(g2_data.get("regime1_rows", []), key=lambda r: r["gamma2"])),
        ("II (1.50, 2.90)", sorted(g2_data.get("regime2_rows", []), key=lambda r: r["gamma2"])),
        ("III (1.80, 3.70)", sorted(g2_data.get("rows", []), key=lambda r: r["gamma2"])),
    ]
    lines.extend([
        r"\subsection{All-regime gas polytropic exponent sensitivity ($\gamma_2$)}",
        r"",
        r"\begin{table}[H]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Paired single-bubble and tandem sensitivity to gas polytropic exponent $\gamma_2$ across Regimes I, II, and III at $N_R = 32$, $\gamma_w = 1.50$, $\Pi_s = 353$. Each amplification ratio is normalised by the single-bubble baseline at identical $\gamma_2$.}",
        r"\label{tab:s7_gamma2}",
        r"\begin{tabular}{@{}l r r r r r r r r r@{}}",
        r"\toprule",
        r"Regime ($\eta,\beta$) & $\gamma_2$ & $p_w^{(0)}$ (MPa) & $p_w$ (MPa) & $\mathcal{A}_1$ & $\mathcal{A}$ & $\mathcal{A}_{\mathcal{E}}$ & $t_{c,2}^*$ & $t_{\mathrm{pk}}^*$ & $r_{\mathrm{dam}}/R_2$ \\",
        r"\midrule",
    ])
    for gi, (glabel, rows) in enumerate(groups):
        if not rows:
            continue
        if gi > 0:
            lines.append(r"\addlinespace[2pt]")
        for r in rows:
            lines.append(
                f"{glabel} & {fmt_num(r['gamma2'], 2)} & {fmt_num(r['single_pw_MPa'], 1)} & "
                f"{fmt_num(r['tandem_pw_MPa'], 1)} & {fmt_num(r['A_1'], 3)} & "
                f"{fmt_num(r['A_pw'], 3)} & {fmt_num(r['A_Ew'], 3)} & "
                f"{fmt_num(r['tc2_nd'], 3)} & {fmt_num(r['pw_max_t_nd'], 3)} & "
                f"{fmt_num(r['r_dam_nd'], 2)} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", r""])


def write_campaign_c_table(lines, camp_c):
    type_order = {"single": 0, "aligned": 1, "staggered": 2, "aligned3": 3, "staggered3": 4}
    rows = sorted(
        camp_c.items(),
        key=lambda kv: (type_order.get(kv[1]["curtain_type"], 9), kv[1]["eta"], kv[1]["lambda_y"]),
    )
    single_by_ly = {
        round(v["lambda_y"], 2): v for v in camp_c.values() if v["curtain_type"] == "single"
    }
    lines.extend([
        r"\subsection{Campaign C: two-dimensional periodic bubble curtains ($N_R = 24$)}",
        r"",
        r"{\scriptsize",
        r"\setlength{\tabcolsep}{2.9pt}",
        r"\begin{longtable}{@{}l r r r r r r r r r r@{}}",
        r"\caption{Complete Campaign C dataset for two-dimensional periodic bubble curtains ($n=" + str(len(rows)) + r"$ runs, $N_R = 24$, $\gamma_w = 1.50$, $\Pi_s = 353$). Amplification factors are normalised by the matching single-row baseline at identical $\lambda_y$.} \label{tab:s8_camp_c} \\",
        r"\toprule",
        r"Topology & $\eta$ & $\beta$ & $\lambda_y$ & Grid & $p_{w,\max}/p_s$ & MPa & $t_{c,2}^*$ & $\mathcal{A}_{\mathrm{curt}}$ & $\mathcal{I}_{w,\mathrm{ctr}}$ & $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{int}}$ \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{11}{@{}l@{}}{\small\textit{Table \ref{tab:s8_camp_c} continued.}} \\",
        r"\toprule",
        r"Topology & $\eta$ & $\beta$ & $\lambda_y$ & Grid & $p_{w,\max}/p_s$ & MPa & $t_{c,2}^*$ & $\mathcal{A}_{\mathrm{curt}}$ & $\mathcal{I}_{w,\mathrm{ctr}}$ & $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{int}}$ \\",
        r"\midrule",
        r"\endhead",
        r"\midrule \multicolumn{11}{r@{}}{\small\textit{Continued on next page}} \\ \endfoot",
        r"\bottomrule \endlastfoot",
    ])
    for _, r in rows:
        ctype = r["curtain_type"]
        ref = single_by_ly.get(round(r["lambda_y"], 2))
        a_curt = 1.0 if ctype == "single" else (r["pw_max_global_ps"] / ref["pw_max_global_ps"] if ref else None)
        mpa = r["pw_max_global_Pa"] / 1e6
        lines.append(
            f"{tex_esc(ctype)} & {fmt_num(r['eta'], 1)} & {fmt_num(r['beta'], 1)} & "
            f"{fmt_num(r['lambda_y'], 1)} & ${r['nx']}\\times{r['ny']}$ & "
            f"{fmt_num(r['pw_max_global_ps'], 3)} & {fmt_num(mpa, 1)} & "
            f"{fmt_num(r['t_c2_nd'], 3)} & {fmt_num(a_curt, 3)} & "
            f"{fmt_num(r['Iw_center'], 1)} & {fmt_num(r['Ew_exc_int'], 4)} \\\\"
        )
    lines.extend([r"\end{longtable}", r"}", r""])


def write_flagships_table(lines, flag_meta):
    summaries = flag_meta.get("summaries", {})
    order = [
        ("flag_single", r"Single ($\eta=0$)"),
        ("flag_focus", r"Focusing ($1.00, 2.40$)"),
        ("flag_shield", r"Shielding ($1.50, 2.90$)"),
        ("flag_backfire", r"Backfire ($1.80, 3.70$)"),
        ("flag_curt_aligned", rf"Curt.\ aligned ($\lambda_y={fmt_num(flag_meta.get('curtain_ly'), 1)}$)"),
        ("flag_curt_staggered", rf"Curt.\ staggered ($\lambda_y={fmt_num(flag_meta.get('curtain_ly'), 1)}$)"),
    ]
    lines.extend([
        r"\subsection{High-resolution GPU flagship simulations}",
        r"",
        r"\begin{table}[H]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\caption{High-resolution CUDA FP64 flagship runs from \texttt{flagships\_meta.json} ($\gamma_w = 1.50$, $\Pi_s = 353$). Wall times correspond to single-GPU execution on an NVIDIA GeForce RTX 3050.}",
        r"\label{tab:s9_flagships}",
        r"\begin{tabular}{@{}l r c r r r r r r r r@{}}",
        r"\toprule",
        r"Flagship & $N_R$ & Grid & Steps & Time (s) & $p_{w,\max}/p_s$ & MPa & $\mathcal{I}_{w,\mathrm{ctr}}$ & $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{int}}$ & $r_{\mathrm{dam}}/R_2$ & $V_{\max}$ \\",
        r"\midrule",
    ])
    for key, label in order:
        if key not in summaries:
            continue
        r = summaries[key]
        vmax = read_vmax(os.path.join(DATA_DIR, "flagships", key, "time_series.csv"))
        mpa = r["pw_max_global_Pa"] / 1e6
        lines.append(
            f"{label} & {r['nr']} & ${r['nx']}\\times{r['ny']}$ & {r['steps']} & "
            f"{fmt_num(r['wall_time_s'], 1)} & {fmt_num(r['pw_max_global_ps'], 3)} & "
            f"{fmt_num(mpa, 1)} & {fmt_num(r['Iw_center'], 1)} & "
            f"{fmt_num(r['Ew_exc_int'], 4)} & {fmt_num(r['r_dam_nd'], 2)} & "
            f"{fmt_num(vmax, 5)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", r""])


def write_optional_curtain_grid(lines, path):
    data = load_json(path)
    res_map = data.get("resolutions", {})
    lines.extend([
        r"\subsection{Two-dimensional curtain grid convergence ($\lambda_y = 6.5, \eta = 1.0, \beta = 2.6$)}",
        r"",
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Three-level curtain grid-convergence summary from \texttt{data/validation/curtain\_\allowbreak grid\_\allowbreak convergence.json} (\texttt{single\_nr48} exceeded the $360\,$s batch timeout and is omitted).}",
        r"\label{tab:s10_curt_grid}",
        r"\begin{tabular}{@{}l r r r r r r r@{}}",
        r"\toprule",
        r"Topology & $N_R$ & Grid & $p_{w,\max}/p_s$ & MPa & $t_{c,2}^*$ & $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{int}}$ & $V_{\max}$ \\",
        r"\midrule",
    ])
    if res_map:
        for res_key in sorted(res_map.keys(), key=lambda k: res_map[k].get("nr", 0)):
            grp = res_map[res_key]
            nr = grp.get("nr", "--")
            for topo in ("single", "aligned", "staggered"):
                r = grp.get(topo)
                if not r:
                    continue
                vmax = max(r.get("V1_max", 0.0), r.get("V2_max", 0.0))
                mpa = r.get("pw_max_global_Pa", 0.0) / 1e6
                lines.append(
                    f"{topo.capitalize()} & {nr} & ${r['nx']}\\times{r['ny']}$ & "
                    f"{fmt_num(r.get('pw_max_global_ps'), 3)} & {fmt_num(mpa, 1)} & "
                    f"{fmt_num(r.get('t_c2_nd'), 4)} & {fmt_num(r.get('Ew_exc_int'), 4)} & "
                    f"{fmt_num(vmax, 5)} \\\\"
                )
            lines.append(
                r"\multicolumn{8}{@{}l@{}}{\scriptsize Contrast at $N_R=" + str(nr)
                + r"$: $p_{w,\mathrm{stag}}/p_{w,\mathrm{alig}} = " + fmt_num(grp.get("pw_stag_over_alig"), 4)
                + r"$, $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{stag}}/\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{alig}} = "
                + fmt_num(grp.get("Ew_exc_stag_over_alig"), 4) + r"$.} \\"
            )
            if res_key != sorted(res_map.keys(), key=lambda k: res_map[k].get("nr", 0))[-1]:
                lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", r""])


def write_optional_curtain_beta2(lines, path):
    data = load_json(path)
    lines.extend([
        r"\subsection{Two-dimensional curtain separation sweep ($\beta = 2.0, \eta = 1.0$)}",
        r"",
        r"{\footnotesize",
        r"\begin{longtable}{@{}l r r r r r r r@{}}",
        r"\caption{Curtain separation sweep at $\beta = 2.0$ ($\lambda_y^* = 5.04$) from \texttt{data/curtain\_\allowbreak beta2\_\allowbreak results.json}.} \label{tab:s11_curt_beta2} \\",
        r"\toprule",
        r"Run ID & $\eta$ & $\beta$ & $\lambda_y$ & $p_{w,\max}/p_s$ & $\mathcal{A}_{\mathrm{curt}}$ & $t_{c,2}^*$ & $\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{int}}$ \\",
        r"\midrule",
        r"\endfirsthead",
        r"\bottomrule \endlastfoot",
    ])
    if isinstance(data, dict) and "rows" in data:
        items = [(r.get("name", f"row_{i}"), r) for i, r in enumerate(data["rows"])]
    elif isinstance(data, dict):
        items = sorted(data.items())
    else:
        items = [(r.get("name", f"row_{i}"), r) for i, r in enumerate(data)]
    for name, r in items:
        lines.append(
            f"\\texttt{{{tex_esc(name)}}} & {fmt_num(r.get('eta'), 2)} & "
            f"{fmt_num(r.get('beta'), 2)} & {fmt_num(r.get('lambda_y'), 2)} & "
            f"{fmt_num(r.get('pw_max_global_ps', r.get('pw_max_ps')), 3)} & "
            f"{fmt_num(r.get('A_pw'), 3)} & "
            f"{fmt_num(r.get('t_c2_nd', r.get('tc2_nd')), 3)} & "
            f"{fmt_num(r.get('Ew_exc_int'), 4)} \\\\"
        )
    lines.extend([r"\end{longtable}", r"}", r""])


def main():
    val = load_json(os.path.join(DATA_DIR, "validation", "validation_report.json"))
    camp_a = load_json(os.path.join(DATA_DIR, "campaign_a_results.json"))
    camp_b = load_json(os.path.join(DATA_DIR, "campaign_b_results.json"))
    camp_c = load_json(os.path.join(DATA_DIR, "campaign_c_results.json"))
    g2_data = load_json(os.path.join(DATA_DIR, "gamma2_sensitivity.json"))
    flag_meta = load_json(os.path.join(DATA_DIR, "flagships", "flagships_meta.json"))

    theory_path = os.path.join(DATA_DIR, "theory_analysis.json")
    theory = load_json(theory_path) if os.path.exists(theory_path) else None

    lines = [
        "% Auto-generated by src/build_supplementary_tables.py — DO NOT EDIT BY HAND.",
        "",
    ]

    write_validation_tables(lines, val)
    write_campaign_a_table(lines, camp_a)
    write_campaign_b_tables(lines, camp_b, theory)
    write_gamma2_table(lines, g2_data)
    write_campaign_c_table(lines, camp_c)
    write_flagships_table(lines, flag_meta)

    opt_curt_grid = os.path.join(DATA_DIR, "validation", "curtain_grid_convergence.json")
    if os.path.exists(opt_curt_grid):
        write_optional_curtain_grid(lines, opt_curt_grid)
    else:
        lines.append("% Optional file absent: data/validation/curtain_grid_convergence.json")

    opt_curt_beta2 = os.path.join(DATA_DIR, "curtain_beta2_results.json")
    if os.path.exists(opt_curt_beta2):
        write_optional_curtain_beta2(lines, opt_curt_beta2)
    else:
        lines.append("% Optional file absent: data/curtain_beta2_results.json")

    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    with open(OUT_TEX, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {OUT_TEX} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
