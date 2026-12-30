"""Publication-grade figure generator (Figures 1-10).

Adheres to rigorous editorial and cartographic standards:
  - Full-width figures at 5.32 in (13.5 cm) so fonts render cleanly at 1:1
    print scale (8.5-9 pt labels, 7.5-8 pt ticks/legends).
  - STIX/Times serif typography with italic panel labels (a), (b), (c).
  - Restrained, colourblind-safe, greyscale-legible palette paired with distinct
    line styles and open/filled markers.
  - Perceptually uniform/clean colormaps: gray_r (schlieren), YlOrRd (pressure),
    RdBu_r (diverging amplification maps centred at unity).
"""
import json
import os
import struct
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.interpolate import griddata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA_DIR = os.path.join(ROOT, "data")
VAL_DIR = os.path.join(DATA_DIR, "validation")
FLAG_DIR = os.path.join(DATA_DIR, "flagships")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 1:1 print typography (5.32 in = 13.5 cm)
FIG_W = 5.32
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.edgecolor": "#222222",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

# Restrained colourblind-safe categorical palette
C_NAVY = "#004488"     # Single baseline
C_CRIM = "#B2182B"     # Regime I (Focusing) / Staggered curtains
C_BLUE = "#2166AC"     # Regime II (Shielding) / Aligned curtains
C_OCHR = "#D95F02"     # Regime III (Giant-bubble backfire)
C_CHAR = "#333333"     # Neutral / theoretical curves
C_GREY = "#777777"     # Reference lines / secondary ticks
C_TEAL = "#1B7837"     # Accent curve (distinct in luminance)
C_PURP = "#5E3C99"     # Accent curve (eta=1.4 curtain)


def save_fig(fig, name):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"))
    plt.close(fig)
    print(f"Saved {name}.pdf / .png")


def read_snapshot(path):
    with open(path, "rb") as f:
        nx, ny = struct.unpack("ii", f.read(8))
        t_nd, = struct.unpack("d", f.read(8))
        x = np.fromfile(f, np.float32, nx)
        y = np.fromfile(f, np.float32, ny)
        fld = np.fromfile(f, np.float32, nx * ny * 6).reshape(6, ny, nx)
    return t_nd, x, y, fld


def read_axis_wall_hist(path):
    with open(path, "rb") as f:
        nt, ny_w, nx_a = struct.unpack("iii", f.read(12))
        t = np.fromfile(f, np.float32, nt)
        rw = np.fromfile(f, np.float32, ny_w)
        xa = np.fromfile(f, np.float32, nx_a)
        wall = np.fromfile(f, np.float32, nt * ny_w).reshape(nt, ny_w)
        ax_p = np.fromfile(f, np.float32, nt * nx_a).reshape(nt, nx_a)
        ax_a = np.fromfile(f, np.float32, nt * nx_a).reshape(nt, nx_a)
    return t, rw, xa, wall, ax_p, ax_a


def panel_label(ax, txt, x=-0.16, y=1.06):
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")


def make_fig1():
    """Problem schematic: (a) axisymmetric tandem pair; (b) 2D periodic aligned vs staggered curtains."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.38), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # (a) Axisymmetric tandem pair
    ax = axes[0]
    ax.set_xlim(-6.5, 0.75)
    ax.set_ylim(-2.30, 2.25)
    ax.set_aspect("equal")
    ax.axis("off")

    wall = patches.Rectangle((0.0, -2.0), 0.36, 4.0, facecolor="#e6e6e6", edgecolor=C_CHAR, lw=0.7, hatch="////")
    ax.add_patch(wall)
    ax.plot([0, 0], [-2.0, 2.0], color="k", lw=1.4)
    ax.text(0.18, 2.08, "Rigid wall\n($x=0$)", ha="center", va="bottom", fontsize=6.8)

    ax.plot([-6.3, 0.0], [0, 0], color=C_CHAR, ls="-.", lw=0.6)
    ax.text(-6.28, 0.12, "$r=0$", fontsize=6.8, va="bottom", color=C_CHAR)

    # Incident planar shock
    xsh = -5.45
    ax.plot([xsh, xsh], [-1.9, 1.9], color=C_CRIM, lw=1.6)
    for yy in [-1.15, 0.0, 1.15]:
        ax.annotate("", xy=(xsh + 0.65, yy), xytext=(xsh + 0.02, yy),
                    arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.0))
    ax.text(xsh - 0.12, 1.25, "Shock\n$p_s,\\,u_s$", color=C_CRIM, ha="right", va="center", fontsize=6.8)

    # Bubbles
    b2 = patches.Circle((-1.5, 0.0), 1.0, facecolor="#dce9f2", edgecolor=C_NAVY, lw=1.0)
    b1 = patches.Circle((-4.0, 0.0), 0.75, facecolor="#eaf2f8", edgecolor=C_NAVY, lw=1.0)
    ax.add_patch(b2)
    ax.add_patch(b1)
    ax.text(-1.5, 0.0, "Bubble 2\n$R_2$", ha="center", va="center", fontsize=6.6, color=C_NAVY)
    ax.text(-4.0, 0.0, "Bubble 1\n$\\eta R_2$", ha="center", va="center", fontsize=6.3, color=C_NAVY)

    # Blast / rarefaction wave fronts
    arc_b = patches.Arc((-4.0, 0.0), 2.35, 2.35, theta1=-36, theta2=36, color=C_OCHR, ls="--", lw=1.0)
    ax.add_patch(arc_b)
    ax.text(-2.78, 1.08, "Blast $p_{b,1}$ /\nshadow", color=C_OCHR, fontsize=6.3, ha="center", va="bottom")

    # Dimension arrows
    ax.plot([-1.5, -1.5], [-1.02, -1.60], color=C_GREY, ls=":", lw=0.55)
    ax.plot([-4.0, -4.0], [-0.77, -1.60], color=C_GREY, ls=":", lw=0.55)
    ax.annotate("", xy=(0.0, -1.48), xytext=(-1.5, -1.48), arrowprops=dict(arrowstyle="<->", color=C_CHAR, lw=0.75))
    ax.text(-0.75, -1.62, r"$\gamma_w R_2$", ha="center", va="top", fontsize=6.8)
    ax.annotate("", xy=(-1.5, -1.48), xytext=(-4.0, -1.48), arrowprops=dict(arrowstyle="<->", color=C_CHAR, lw=0.75))
    ax.text(-2.75, -1.62, r"$\beta R_2$", ha="center", va="top", fontsize=6.8)

    ax.text(-6.45, 2.08, "($a$)", fontsize=8.5, va="bottom", ha="left")
    ax.text(-3.1, 2.08, "Axisymmetric tandem pair", fontsize=7.8, va="bottom", ha="center")

    # (b) 2D periodic aligned vs staggered curtains
    ax = axes[1]
    ax.set_xlim(-5.5, 0.72)
    ax.set_ylim(-2.30, 2.25)
    ax.set_aspect("equal")
    ax.axis("off")

    wall2 = patches.Rectangle((0.0, -2.0), 0.36, 4.0, facecolor="#e6e6e6", edgecolor=C_CHAR, lw=0.7, hatch="////")
    ax.add_patch(wall2)
    ax.plot([0, 0], [-2.0, 2.0], color="k", lw=1.4)
    ax.text(0.18, 2.08, "Rigid wall\n($x=0$)", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(0.0, color=C_GREY, ls="-", lw=0.5)

    # Top: Aligned
    ax.text(-4.55, 1.92, "Aligned (shadowing)", fontsize=6.6, color=C_BLUE, va="top", ha="left")
    poly_sh = patches.Polygon([[-3.1, 1.38], [-1.45, 1.24], [-1.45, 0.66], [-3.1, 0.52]],
                              facecolor="#c6dbef", alpha=0.55, edgecolor="none")
    ax.add_patch(poly_sh)
    ax.add_patch(patches.Circle((-1.45, 0.95), 0.39, facecolor="#dce9f2", edgecolor=C_BLUE, lw=0.9))
    ax.add_patch(patches.Circle((-3.1, 0.95), 0.39, facecolor="#eaf2f8", edgecolor=C_BLUE, lw=0.9))

    # Bottom: Staggered
    ax.text(-4.55, -2.09, "Staggered (wave focusing)", fontsize=6.6, color=C_CRIM, va="top", ha="left")
    ax.add_patch(patches.Circle((-1.45, -1.03), 0.39, facecolor="#f4d4d4", edgecolor=C_CRIM, lw=0.9))
    ax.add_patch(patches.Circle((-3.1, -0.46), 0.38, facecolor="#fae5e5", edgecolor=C_CRIM, lw=0.9))
    ax.add_patch(patches.Circle((-3.1, -1.60), 0.38, facecolor="#fae5e5", edgecolor=C_CRIM, lw=0.9))
    ax.annotate("", xy=(-1.88, -0.90), xytext=(-2.78, -0.70),
                arrowprops=dict(arrowstyle="->", color=C_CRIM, ls="--", lw=0.85))
    ax.annotate("", xy=(-1.88, -1.16), xytext=(-2.78, -1.36),
                arrowprops=dict(arrowstyle="->", color=C_CRIM, ls="--", lw=0.85))

    # Pitch arrow
    ax.annotate("", xy=(-3.72, -0.46), xytext=(-3.72, -1.60),
                arrowprops=dict(arrowstyle="<->", color=C_CHAR, lw=0.75))
    ax.text(-3.84, -1.03, r"$\lambda_y R_2$", ha="right", va="center", fontsize=6.6, rotation=90)

    # Incident shock
    ax.plot([-4.8, -4.8], [-1.9, 1.9], color=C_CRIM, lw=1.6)
    ax.annotate("", xy=(-4.15, 0.95), xytext=(-4.78, 0.95), arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.0))
    ax.annotate("", xy=(-4.15, -1.0), xytext=(-4.78, -1.0), arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.0))

    ax.text(-5.4, 2.08, "($b$)", fontsize=8.5, va="bottom", ha="left")
    ax.text(-2.6, 2.08, "Periodic 2D curtains", fontsize=7.8, va="bottom", ha="center")

    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.04, top=0.92, wspace=0.05)
    save_fig(fig, "fig1_schematic")


def make_fig2():
    """Verification & grid convergence (2x2)."""
    with open(os.path.join(VAL_DIR, "validation_report.json")) as f:
        rep = json.load(f)
    with open(os.path.join(DATA_DIR, "campaign_a_results.json")) as f:
        res_a = json.load(f)
    km = np.load(os.path.join(VAL_DIR, "keller_miksis.npz"))
    ts_ray = np.genfromtxt(os.path.join(VAL_DIR, "b3_rayleigh", "time_series.csv"), delimiter=",", names=True)

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.15))

    # (a) 1D shock reflection
    ax = axes[0, 0]
    ts_sh = np.genfromtxt(os.path.join(VAL_DIR, "b2_shock", "time_series.csv"), delimiter=",", names=True)
    p_ref_ps = rep["b2_p_ref_exact_MPa"] / 35.3
    ax.plot(ts_sh["t_nd"], ts_sh["pw_ctr_ps"], color=C_NAVY, lw=1.25, label="WENO5-Z/HLLC")
    ax.axhline(p_ref_ps, color=C_CRIM, ls="--", lw=1.0, label=rf"Exact R–H (${p_ref_ps:.3f}$)")
    ax.set_xlabel(r"$t / t_c^*$")
    ax.set_ylabel(r"$p_w / p_s$")
    ax.set_ylim(-0.08, 2.48)
    ax.legend(frameon=False, loc="lower right", fontsize=6.6)
    ax.text(0.05, 0.68,
            f"Contact err.: {rep['b1_contact_p_err']:.1e}\nShock err.: {rep['b2_shock_p_err']:.1e}",
            transform=ax.transAxes, fontsize=6.5, va="top",
            bbox=dict(boxstyle="square,pad=0.25", fc="#f7f7f7", ec="#cccccc", lw=0.5))
    panel_label(ax, "($a$)")

    # (b) Rayleigh collapse vs Keller-Miksis ODE
    ax = axes[0, 1]
    ax.plot(km["t_nd"], km["R_nd"], color=C_CRIM, lw=1.25, label="Keller–Miksis ODE")
    R_dns = np.cbrt(np.maximum(ts_ray["V2"], 1e-12))
    step = max(1, len(ts_ray) // 36)
    ax.plot(ts_ray["t_nd"][::step], R_dns[::step], "o", mfc="none", mec=C_NAVY, ms=3.2, mew=0.75,
            label="DNS ($N_R=48$)")
    ax.set_xlabel(r"$t / (R_0\sqrt{\rho_0/p_\infty})$")
    ax.set_ylabel(r"$R(t) / R_0$")
    ax.set_xlim(0.0, 1.15)
    ax.set_ylim(0.0, 1.08)
    ax.legend(frameon=False, loc="lower left", fontsize=6.6)
    ax.text(0.05, 0.42, "Finite-domain\n$p_{\\infty,\\mathrm{eff}}=0.938\\,p_\\infty$",
            transform=ax.transAxes, fontsize=6.0, color=C_GREY, va="center")
    panel_label(ax, "($b$)")

    # (c) Single-bubble stand-off scaling
    ax = axes[1, 0]
    pts = sorted([(v["gamma_w"], v["pw_max_global_ps"]) for v in res_a.values() if abs(v["ps_ratio"] - 353.0) < 1.0])
    gws = np.array([p[0] for p in pts])
    pws = np.array([p[1] for p in pts])
    ax.loglog(gws, pws, "s-", color=C_NAVY, lw=1.2, ms=4.0, label=r"Present DNS ($N_R=48$)")
    m = gws >= 1.24
    c_fit = np.polyfit(np.log(gws[m]), np.log(pws[m]), 1)
    gl = np.linspace(1.20, 5.2, 40)
    ax.loglog(gl, np.exp(c_fit[1]) * gl**c_fit[0], "--", color=C_CRIM, lw=1.0,
              label=rf"$\propto \gamma_w^{{{c_fit[0]:.2f}}}$ ($\gamma_w\geq 1.25$)")
    ax.axhline(p_ref_ps, color=C_GREY, ls=":", lw=0.85, label=r"$p_{\mathrm{ref}}/p_s$")
    ax.set_xlabel(r"Stand-off distance $\gamma_w = H_2 / R_2$")
    ax.set_ylabel(r"$p_{w,\max}^{(0)} / p_s$")
    ax.set_xticks([1.1, 1.5, 2.0, 3.0, 5.0])
    ax.set_xticklabels(["1.1", "1.5", "2.0", "3.0", "5.0"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([2, 5, 10, 20, 60])
    ax.set_yticklabels(["2", "5", "10", "20", "60"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, fontsize=6.4, loc="upper right")
    panel_label(ax, "($c$)")

    # (d) Grid convergence of centerline wall pressure
    ax = axes[1, 1]
    styles = [(32, C_GREY, ":"), (48, C_BLUE, "--"), (64, C_OCHR, "-."), (96, C_CHAR, "-")]
    for nr, col, ls in styles:
        p = os.path.join(VAL_DIR, f"b4_grid_single_nr{nr}", "time_series.csv")
        if os.path.exists(p):
            ts = np.genfromtxt(p, delimiter=",", names=True)
            ax.plot(ts["t_nd"], ts["pw_ctr_ps"], color=col, ls=ls, lw=1.1, label=f"$N_R={nr}$")
    ax.set_xlim(0.9, 1.48)
    ax.set_xlabel(r"$t / t_c^*$")
    ax.set_ylabel(r"$p_w(0, t) / p_s$")
    ax.legend(frameon=False, loc="upper right", fontsize=6.6)
    ac = rep.get("b4_amplification_convergence", {})
    if ac:
        ax.text(0.04, 0.95,
                f"Tandem $\\mathcal{{A}}$:\n$N_R=32$: {ac['nr32']:.2f}\n$N_R=48$: {ac['nr48']:.2f}\n$N_R=64$: {ac['nr64']:.2f}",
                transform=ax.transAxes, fontsize=6.1, ha="left", va="top",
                bbox=dict(boxstyle="square,pad=0.25", fc="#f7f7f7", ec="#cccccc", lw=0.5))
    panel_label(ax, "($d$)")

    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.10, top=0.94, hspace=0.38, wspace=0.30)
    save_fig(fig, "fig2_validation")


def make_fig3():
    """High-res split schlieren/pressure snapshots comparing all three regimes (3 rows x 5 cols)."""
    with open(os.path.join(DATA_DIR, "theory_analysis.json")) as f:
        th = json.load(f)
    ex = th["extrema"]

    rows_spec = [
        ("flag_focus", f"($a$) Regime I — focusing ($\\eta={ex['focus']['eta']:.2f},\\,\\beta={ex['focus']['beta']:.2f}$)", [2, 4, 6, 8, 10]),
        ("flag_shield", f"($b$) Regime II — shielding ($\\eta={ex['shield']['eta']:.2f},\\,\\beta={ex['shield']['beta']:.2f}$)", [2, 5, 8, 11, 13]),
        ("flag_backfire", f"($c$) Regime III — backfire ($\\eta={ex['backfire']['eta']:.2f},\\,\\beta={ex['backfire']['beta']:.2f}$)", [3, 6, 9, 12, 14]),
    ]

    fig = plt.figure(figsize=(FIG_W, 4.95))
    gs = GridSpec(3, 5, figure=fig, left=0.09, right=0.89, bottom=0.08, top=0.93, wspace=0.07, hspace=0.36)
    im_p = None

    for row, (cname, label, idxs) in enumerate(rows_spec):
        cdir = os.path.join(FLAG_DIR, cname)
        files = sorted([f for f in os.listdir(cdir) if f.startswith("snap_") and f.endswith(".bin")])
        chosen = [files[min(i, len(files) - 1)] for i in idxs]
        _, x0, y0, f0 = read_snapshot(os.path.join(cdir, files[0]))
        a_col = np.where(np.any(f0[3] > 0.2, axis=0))[0]
        x_lo = max(-7.5, float(x0[a_col[0]]) - 0.65) if len(a_col) else -5.5
        xlim = (x_lo, 0.0)
        rlim = 2.15 if row < 2 else 2.55

        for col, fn in enumerate(chosen):
            ax = fig.add_subplot(gs[row, col])
            t_nd, x, y, fld = read_snapshot(os.path.join(cdir, fn))
            mx = (x >= xlim[0]) & (x <= xlim[1])
            my = y <= rlim
            xs, ys = x[mx], y[my]
            p_sub = fld[0][np.ix_(my, mx)]
            s_sub = np.log10(np.maximum(fld[2][np.ix_(my, mx)], 1.5e-2))
            a_sub = fld[3][np.ix_(my, mx)]

            # Top half: grayscale numerical schlieren; Bottom half: light-to-dark YlOrRd pressure
            ax.pcolormesh(xs, ys, s_sub, cmap="gray_r", vmin=-1.3, vmax=1.5, shading="auto", rasterized=True)
            im_p = ax.pcolormesh(xs, -ys, p_sub, cmap="YlOrRd", vmin=0.0, vmax=5.5, shading="auto", rasterized=True)
            ax.contour(xs, ys, a_sub, levels=[0.5], colors=[C_NAVY], linewidths=0.65)
            ax.contour(xs, -ys, a_sub, levels=[0.5], colors=["k"], linewidths=0.65)
            ax.axhline(0.0, color=C_CHAR, lw=0.35, ls="--")
            ax.axvline(0.0, color="k", lw=1.35)
            ax.set_xlim(xlim)
            ax.set_ylim(-rlim, rlim)
            ax.set_aspect("equal")
            ax.set_xticks([-6, -4, -2])
            ax.set_yticks([-2, 0, 2])
            ax.tick_params(labelsize=6.1, length=2.0)
            ax.set_title(rf"$t^*={t_nd:.2f}$", fontsize=6.9, pad=2)
            if col == 0:
                ax.set_ylabel(r"$r/R_2$", fontsize=7.5)
                ax.text(0.0, 1.24, label, transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left")
            else:
                ax.set_yticklabels([])
            if row == 2:
                ax.set_xlabel(r"$x/R_2$", fontsize=7.5)
            else:
                ax.set_xticklabels([])
            # Subtle, non-overlapping wave annotations on key frames
            if row == 0 and col == 0:
                ax.text(-5.6, 1.65, "IS", fontsize=5.8, color=C_CHAR, ha="center", va="center")
            elif row == 0 and col == 2:
                ax.text(-1.95, -1.55, "Focus", fontsize=5.2, color="#67001F", ha="center", va="center",
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.65))
            elif row == 1 and col == 2:
                ax.text(-1.25, -1.60, "Shadow", fontsize=5.0, color="#053061", ha="center", va="center",
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.72))
            elif row == 2 and col == 2:
                ax.text(-1.85, -1.72, "Late\nblast", fontsize=4.8, color="#67001F", ha="center", va="center",
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.72))

    cax = fig.add_axes([0.908, 0.20, 0.016, 0.60])
    cb = fig.colorbar(im_p, cax=cax)
    cb.set_label(r"$p / p_s$", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.0)
    fig.text(0.49, 0.968, "Top half: numerical schlieren  |  Bottom half: pressure $p/p_s$",
             ha="center", va="center", fontsize=7.3, color=C_CHAR)
    save_fig(fig, "fig3_axi_snapshots")


def make_fig4():
    """Axis x-t wave diagrams and centerline wall pressure histories (4 columns)."""
    cases = [
        ("flag_single", "($a$) Single", C_NAVY),
        ("flag_focus", "($b$) Focusing", C_CRIM),
        ("flag_shield", "($c$) Shielding", C_BLUE),
        ("flag_backfire", "($d$) Backfire", C_OCHR),
    ]
    fig = plt.figure(figsize=(FIG_W, 3.65))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.55, 1.0],
                  left=0.085, right=0.892, bottom=0.12, top=0.90, hspace=0.38, wspace=0.30)
    im = None
    for k, (cname, title, col) in enumerate(cases):
        cdir = os.path.join(FLAG_DIR, cname)
        t, rw, xa, wall, ax_p, ax_a = read_axis_wall_hist(os.path.join(cdir, "axis_wall_hist.bin"))
        ts = np.genfromtxt(os.path.join(cdir, "time_series.csv"), delimiter=",", names=True)
        with open(os.path.join(cdir, "summary.json")) as f:
            sm = json.load(f)
        tmax = min(float(t[-1]), 4.4)

        ax = fig.add_subplot(gs[0, k])
        mx = (xa >= -6.5) & (xa <= 0.0)
        im = ax.pcolormesh(xa[mx], t, np.clip(ax_p[:, mx], 0.0, 5.0), cmap="YlOrRd",
                           vmin=0.0, vmax=5.0, shading="auto", rasterized=True)
        ax.contour(xa[mx], t, ax_a[:, mx], levels=[0.5], colors=[C_NAVY], linewidths=0.7)
        ax.set_xlim(-6.5, 0.0)
        ax.set_ylim(0.0, tmax)
        ax.set_xticks([-6, -4, -2, 0])
        ax.set_xlabel(r"$x/R_2$", fontsize=7.5)
        ax.tick_params(labelsize=6.4)
        if k == 0:
            ax.set_ylabel(r"$t / t_c^*$", fontsize=8.0)
        ax.set_title(title, loc="left", fontsize=7.6, pad=3)

        ax2 = fig.add_subplot(gs[1, k])
        ax2.plot(ts["t_nd"], ts["pw_ctr_ps"], color=col, lw=1.05)
        ax2.axhline(2.045, color=C_GREY, ls="--", lw=0.65)
        ax2.set_xlim(0.0, tmax)
        ax2.set_xlabel(r"$t / t_c^*$", fontsize=7.5)
        ax2.tick_params(labelsize=6.4)
        if k == 0:
            ax2.set_ylabel(r"$p_w(0,t)/p_s$", fontsize=8.0)
        pk = float(sm["pw_max_global_ps"])
        ax2.set_title(rf"$\max={pk:.1f}\,p_s$", fontsize=6.6, loc="right", pad=2)
        if k == 1:
            ax.text(-5.2, 2.35, "Blast\nfocus", fontsize=5.0, color="#67001F", ha="center", va="center",
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.68))
        elif k == 3:
            ax2.annotate("2nd", xy=(3.3, float(ts["pw_ctr_ps"].max())), xytext=(2.5, float(ts["pw_ctr_ps"].max()) * 0.85),
                         fontsize=5.2, color=C_OCHR, arrowprops=dict(arrowstyle="->", color=C_OCHR, lw=0.6))

    cax = fig.add_axes([0.912, 0.45, 0.015, 0.43])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$p/p_s$", fontsize=7.8)
    cb.ax.tick_params(labelsize=6.8)
    save_fig(fig, "fig4_xt_diagrams")


def make_fig5():
    """Main Three-Regime Phase Diagram: (a) Primary A_1; (b) Global multi-cycle A."""
    with open(os.path.join(DATA_DIR, "theory_analysis.json")) as f:
        th = json.load(f)
    from theory_analysis import compute_sync_number, model_A1, model_A2_backfire

    core = th["core_rows"]
    etas = np.array([r["eta"] for r in core])
    betas = np.array([r["beta"] for r in core])
    A1 = np.array([r["A_1"] for r in core])
    Ag = np.array([r["A_pw"] for r in core])

    p1 = th["fit_params_A1"]
    p2 = th["fit_params_A2"]
    pv1 = [p1["c_sh"], p1["c_b"], p1["nu"], p1["theta_0"], p1["sigma_t"]]
    pv2 = [p2["c_bf"], p2["eta_bf"], p2["w_eta"], p2["beta_bf"], p2["w_beta"]]

    eg = np.linspace(0.35, 1.85, 120)
    bg = np.linspace(1.70, 6.90, 120)
    EE, BB = np.meshgrid(eg, bg)
    ov = BB < (1.0 + EE + 0.3)

    TH_g = np.zeros_like(EE)
    for i in range(EE.shape[0]):
        for j in range(EE.shape[1]):
            TH_g[i, j] = compute_sync_number(EE[i, j], BB[i, j], 1.5, 353.0, tau_c_free_coeff=0.98)[0]
    A1_mod = np.where(ov, np.nan, model_A1(pv1, EE, BB, TH_g))
    Ag_mod = np.where(ov, np.nan, np.maximum(model_A1(pv1, EE, BB, TH_g), model_A2_backfire(pv2, EE, BB, TH_g)))

    A1_i = np.where(ov, np.nan, griddata((etas, betas), A1, (EE, BB), method="linear"))
    Ag_i = np.where(ov, np.nan, griddata((etas, betas), Ag, (EE, BB), method="linear"))

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.75), sharey=True)
    panels = [
        (axes[0], A1, A1_i, A1_mod, 0.35, 2.25, r"($a$) Primary collapse $\mathcal{A}_1$"),
        (axes[1], Ag, Ag_i, Ag_mod, 0.40, 3.85, r"($b$) Global peak $\mathcal{A}$ (multi-cycle)"),
    ]
    for k, (ax, pts, zi, zm, vmin, vmax, title) in enumerate(panels):
        norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
        cf = ax.contourf(EE, BB, zi, levels=20, cmap="RdBu_r", norm=norm, extend="both")
        eta_ov = np.linspace(0.35, 1.85, 50)
        ax.fill_between(eta_ov, 1.5, 1.0 + eta_ov + 0.3, color="#e6e6e6", hatch="////", edgecolor="#888888", lw=0.45, zorder=3)
        ax.contour(EE, BB, zi, levels=[1.0], colors=["k"], linewidths=1.15, linestyles="-", zorder=4)
        ax.contour(EE, BB, zm, levels=[1.0], colors=[C_CHAR], linewidths=1.1, linestyles="--", zorder=4)
        # Scatter colored by regime/amplitude
        ax.scatter(etas, betas, c=pts, s=22, cmap="RdBu_r", norm=norm, edgecolors="k", linewidths=0.45, zorder=5)
        cb = fig.colorbar(cf, ax=ax, pad=0.025, fraction=0.05)
        cb.set_ticks([0.5, 0.75, 1.0, 1.5, 2.0] if k == 0 else [0.6, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
        cb.ax.tick_params(labelsize=6.6)
        cb.set_label(r"$\mathcal{A}_1$" if k == 0 else r"$\mathcal{A}$", fontsize=7.6)
        ax.set_xlim(0.35, 1.85)
        ax.set_ylim(1.70, 6.90)
        ax.set_xlabel(r"Size ratio $\eta = R_1 / R_2$")
        if k == 0:
            ax.set_ylabel(r"Separation $\beta = d / R_2$")
        ax.set_title(title, loc="left", fontsize=7.8, pad=4.5)

    # Clear regime labels
    axes[0].text(0.80, 2.8, "I\nFocusing", fontsize=6.6, ha="center", va="center", color="#67001F",
                 bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none", alpha=0.72), zorder=6)
    axes[0].text(1.52, 4.3, "Shadowed\n($\\mathcal{A}_1<1$)", fontsize=6.4, ha="center", va="center", color="#053061",
                 bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none", alpha=0.72), zorder=6)
    axes[1].text(0.82, 2.8, "I", fontsize=7.4, fontweight="bold", ha="center", va="center", color="#67001F", zorder=6)
    axes[1].text(1.42, 4.22, "II\nShielding\nwindow", fontsize=5.9, ha="center", va="center", color="#053061",
                 bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.80), zorder=6)
    axes[1].text(1.74, 4.0, "III", fontsize=7.4, fontweight="bold", ha="center", va="center", color="#67001F",
                 bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.75), zorder=6)

    handles = [
        Line2D([0], [0], color="k", lw=1.15, ls="-", label="DNS neutral"),
        Line2D([0], [0], color=C_CHAR, lw=1.1, ls="--", label="Theory neutral"),
    ]
    axes[0].legend(handles=handles, frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.9, fontsize=6.2, loc="upper left")

    fig.subplots_adjust(left=0.085, right=0.955, bottom=0.17, top=0.88, wspace=0.22)
    save_fig(fig, "fig5_regime_map")


def make_fig6():
    """Data collapse vs Synchronisation Number Theta + Parity + Jet enhancement."""
    with open(os.path.join(DATA_DIR, "theory_analysis.json")) as f:
        th = json.load(f)
    from theory_analysis import model_A1, model_A2_backfire

    core = th["core_rows"]
    sens = th["sens_rows"]
    p1, p2 = th["fit_params_A1"], th["fit_params_A2"]
    fm = th["fit_metrics"]
    pv1 = [p1["c_sh"], p1["c_b"], p1["nu"], p1["theta_0"], p1["sigma_t"]]
    pv2 = [p2["c_bf"], p2["eta_bf"], p2["w_eta"], p2["beta_bf"], p2["w_beta"]]

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.38))
    reg_style = {
        "focusing": (C_CRIM, "o", "I: Focusing"),
        "shielding": (C_BLUE, "s", "II: Shielding"),
        "backfire": (C_OCHR, "^", "III: Backfire"),
    }

    # (a) Primary A_1 vs Theta
    ax = axes[0]
    for reg, (col, mk, lbl) in reg_style.items():
        sub = [r for r in core if r["regime"] == reg]
        if sub:
            ax.scatter([r["theta_th"] for r in sub], [r["A_1"] for r in sub],
                       c=col, marker=mk, s=18, edgecolors="k", linewidths=0.35, label=lbl, zorder=4)
    if sens:
        ax.scatter([r["theta_th"] for r in sens], [r["A_1"] for r in sens],
                   facecolors="none", edgecolors=C_CHAR, marker="D", s=17, linewidths=0.65, label="Sens. (out-of-sample)", zorder=5)
    ax.axhline(1.0, color=C_CHAR, ls="--", lw=0.7)
    ax.axvline(1.15, color=C_GREY, ls=":", lw=0.7)
    ax.set_xlabel(r"Synchronisation $\Theta$")
    ax.set_ylabel(r"$\mathcal{A}_1$")
    panel_label(ax, "($a$)", x=-0.22, y=1.04)

    # (b) Parity plot for global three-regime model
    ax = axes[1]
    a_obs = np.array([r["A_pw"] for r in core])
    a_pred = np.array([max(model_A1(pv1, r["eta"], r["beta"], r["theta_th"]),
                           model_A2_backfire(pv2, r["eta"], r["beta"], r["theta_th"])) for r in core])
    for reg, (col, mk, lbl) in reg_style.items():
        idx = [i for i, r in enumerate(core) if r["regime"] == reg]
        if idx:
            ax.scatter(a_obs[idx], a_pred[idx], c=col, marker=mk, s=18, edgecolors="k", linewidths=0.35, zorder=4)
    if sens:
        so = np.array([r["A_pw"] for r in sens])
        sp = np.array([max(model_A1(pv1, r["eta"], r["beta"], r["theta_th"]),
                           model_A2_backfire(pv2, r["eta"], r["beta"], r["theta_th"])) for r in sens])
        ax.scatter(so, sp, facecolors="none", edgecolors=C_CHAR, marker="D", s=17, linewidths=0.65, zorder=5)
    hi = max(float(a_obs.max()), float(a_pred.max())) * 1.05
    ax.plot([0.3, hi], [0.3, hi], color=C_CHAR, ls="--", lw=0.8)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_yticks([1, 2, 3, 4])
    ax.set_xlabel(r"DNS $\mathcal{A}$")
    ax.set_ylabel(r"Model $\mathcal{A}_{\mathrm{mod}}$")
    ax.text(0.95, 0.08, f"$R^2={fm['r2_Ag']:.2f}$\nStrict: {100*fm['reg_acc3']:.0f}%\nDecisive: {100*fm.get('decisive_acc3',1.0):.0f}%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8,
            bbox=dict(boxstyle="square,pad=0.2", fc="#f7f7f7", ec="#cccccc", lw=0.45))
    panel_label(ax, "($b$)", x=-0.22, y=1.04)

    # (c) Peak axial jet speed ratio vs Theta
    ax = axes[2]
    for reg, (col, mk, lbl) in reg_style.items():
        sub = [r for r in core if r["regime"] == reg]
        if sub:
            ax.scatter([r["theta_th"] for r in sub], [r["A_umax"] for r in sub],
                       c=col, marker=mk, s=18, edgecolors="k", linewidths=0.35, zorder=4)
    if sens:
        ax.scatter([r["theta_th"] for r in sens], [r["A_umax"] for r in sens],
                   facecolors="none", edgecolors=C_CHAR, marker="D", s=17, linewidths=0.65, zorder=5)
    ax.axhline(1.0, color=C_CHAR, ls="--", lw=0.7)
    ax.set_xlabel(r"Synchronisation $\Theta$")
    ax.set_ylabel(r"$u_{\mathrm{jet},2} / u_{\mathrm{jet}}^{(0)}$")
    panel_label(ax, "($c$)", x=-0.22, y=1.04)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.99),
               ncol=4, frameon=False, fontsize=6.4, handletextpad=0.35, columnspacing=1.0)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.19, top=0.80, wspace=0.44)
    save_fig(fig, "fig6_sync_collapse")


def make_fig7():
    """Cavitation erosion metrics across all 4 flagship cases + (eta,beta) excess energy map."""
    with open(os.path.join(DATA_DIR, "theory_analysis.json")) as f:
        th = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.25))
    cases = [
        ("flag_single", "Single", C_NAVY, "-"),
        ("flag_focus", "I: Focusing", C_CRIM, "-"),
        ("flag_shield", "II: Shielding", C_BLUE, "--"),
        ("flag_backfire", "III: Backfire", C_OCHR, "-."),
    ]
    for cname, label, col, ls in cases:
        wp = np.genfromtxt(os.path.join(FLAG_DIR, cname, "wall_profile.csv"), delimiter=",", names=True)
        mr = wp["r_nd"] <= 3.5
        axes[0].plot(wp["r_nd"][mr], wp["pw_peak_ps"][mr], color=col, ls=ls, lw=1.15, label=label)
        axes[1].plot(wp["r_nd"][mr], wp["Ew_exc"][mr] / 1e3, color=col, ls=ls, lw=1.15, label=label)

    axes[0].axhline(2.045, color=C_GREY, ls=":", lw=0.7)
    axes[0].set_xlabel(r"$r / R_2$")
    axes[0].set_ylabel(r"$p_{w,\mathrm{peak}} / p_s$")
    axes[0].legend(frameon=False, fontsize=5.9, loc="upper right")
    panel_label(axes[0], "($a$)", x=-0.22, y=1.05)

    axes[1].set_xlabel(r"$r / R_2$")
    axes[1].set_ylabel(r"$\mathcal{E}_{w,\mathrm{exc}}$ ($\mathrm{kJ\,m^{-2}}$)")
    panel_label(axes[1], "($b$)", x=-0.22, y=1.05)

    core = th["core_rows"]
    etas = np.array([r["eta"] for r in core])
    betas = np.array([r["beta"] for r in core])
    AE = np.array([r["A_Ew"] for r in core])
    ax = axes[2]
    norm = TwoSlopeNorm(vmin=min(0.4, float(AE.min())), vcenter=1.0, vmax=max(2.0, float(AE.max())))
    sc = ax.scatter(etas, betas, c=AE, s=26, cmap="RdBu_r", norm=norm, edgecolors="k", linewidths=0.4)
    cb = fig.colorbar(sc, ax=ax, pad=0.03, fraction=0.06)
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label(r"$\mathcal{E}_{w,\mathrm{exc}}/\mathcal{E}_{w,\mathrm{exc}}^{(0)}$", fontsize=7.0)
    ax.set_xlabel(r"$\eta = R_1 / R_2$")
    ax.set_ylabel(r"$\beta = d / R_2$")
    panel_label(ax, "($c$)", x=-0.22, y=1.05)

    fig.subplots_adjust(left=0.095, right=0.955, bottom=0.20, top=0.87, wspace=0.38)
    save_fig(fig, "fig10_erosion_metrics")


def make_fig8():
    """2D periodic curtain flagships: Aligned vs Staggered at identical void fraction."""
    with open(os.path.join(FLAG_DIR, "flagships_meta.json")) as f:
        meta = json.load(f)
    ly = meta["curtain_ly"]
    rlim = 0.5 * ly
    fig = plt.figure(figsize=(FIG_W, 3.45))
    gs = GridSpec(2, 5, figure=fig, left=0.09, right=0.89, bottom=0.11, top=0.84, wspace=0.07, hspace=0.38)
    rows = [
        ("flag_curt_aligned", rf"($a$) Aligned curtain ($\lambda_y={ly:.1f},\,\eta=1.0,\,\beta=2.6$)", [2, 4, 6, 8, 11]),
        ("flag_curt_staggered", rf"($b$) Staggered curtain ($\lambda_y={ly:.1f},\,\eta=1.0,\,\beta=2.6$)", [2, 4, 6, 8, 11]),
    ]
    im_p = None
    for row, (cname, label, idxs) in enumerate(rows):
        cdir = os.path.join(FLAG_DIR, cname)
        files = sorted([f for f in os.listdir(cdir) if f.startswith("snap_") and f.endswith(".bin")])
        chosen = [files[min(i, len(files) - 1)] for i in idxs]
        xlim = (-5.8, 0.0)
        for col, fn in enumerate(chosen):
            ax = fig.add_subplot(gs[row, col])
            t_nd, x, y, fld = read_snapshot(os.path.join(cdir, fn))
            mx = (x >= xlim[0]) & (x <= xlim[1])
            xs = x[mx]
            p_sub = fld[0][:, mx]
            s_sub = np.log10(np.maximum(fld[2][:, mx], 1.5e-2))
            a_sub = fld[3][:, mx]
            pos = y >= 0
            neg = y <= 0
            ax.pcolormesh(xs, y[pos], s_sub[pos, :], cmap="gray_r", vmin=-1.3, vmax=1.5, shading="auto", rasterized=True)
            im_p = ax.pcolormesh(xs, y[neg], p_sub[neg, :], cmap="YlOrRd", vmin=0.0, vmax=4.0, shading="auto", rasterized=True)
            ax.contour(xs, y, a_sub, levels=[0.5], colors=[C_NAVY], linewidths=0.65)
            ax.axhline(0.0, color=C_CHAR, lw=0.35, ls="--")
            ax.axvline(0.0, color="k", lw=1.35)
            ax.set_xlim(xlim)
            ax.set_ylim(-rlim, rlim)
            ax.set_aspect("equal")
            ax.set_xticks([-4, -2])
            ax.set_yticks([-2, 0, 2])
            ax.tick_params(labelsize=6.1, length=2.0)
            ax.set_title(rf"$t^*={t_nd:.2f}$", fontsize=6.9, pad=2)
            if col == 0:
                ax.set_ylabel(r"$y/R_2$", fontsize=7.5)
                ax.text(0.0, 1.19, label, transform=ax.transAxes, fontsize=7.4, va="bottom", ha="left")
            else:
                ax.set_yticklabels([])
            if row == 1:
                ax.set_xlabel(r"$x/R_2$", fontsize=7.5)
            else:
                ax.set_xticklabels([])
            if row == 0 and col == 2:
                ax.text(-2.1, -2.0, "Shadowed", fontsize=5.0, color="#053061", ha="center", va="center")
            elif row == 1 and col == 4:
                ax.text(-2.6, -1.6, "Mach\nfocus", fontsize=4.9, color="#67001F", ha="center", va="center",
                        bbox=dict(boxstyle="square,pad=0.07", fc="white", ec="none", alpha=0.70))

    cax = fig.add_axes([0.908, 0.18, 0.016, 0.58])
    cb = fig.colorbar(im_p, cax=cax)
    cb.set_label(r"$p / p_s$", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.0)
    fig.text(0.49, 0.965, "Top half: numerical schlieren  |  Bottom half: pressure $p/p_s$",
             ha="center", va="center", fontsize=7.3, color=C_CHAR)
    save_fig(fig, "fig8_curtain_snapshots")


def make_fig9():
    """Curtain parametric scaling vs pitch lambda_y and Huygens confluence ratio beta_MS/beta."""
    with open(os.path.join(DATA_DIR, "theory_analysis.json")) as f:
        th = json.load(f)
    b2_path = os.path.join(DATA_DIR, "curtain_beta2_results.json")
    b2_rows = []
    if os.path.exists(b2_path):
        with open(b2_path) as f:
            b2d = json.load(f)
            b2_rows = b2d.get("rows", b2d if isinstance(b2d, list) else [])
    crows = th["curtain_rows"]

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.48))

    ax = axes[0]
    for eta, col, mk in [(1.0, C_CRIM, "o"), (1.4, C_PURP, "^")]:
        al_map = {r["lambda_y"]: r for r in crows if r["curtain_type"] == "aligned" and abs(r["eta"] - eta) < 0.05}
        st_map = {r["lambda_y"]: r for r in crows if r["curtain_type"] == "staggered" and abs(r["eta"] - eta) < 0.05}
        common = sorted(set(al_map.keys()) & set(st_map.keys()))
        if common:
            ax.plot(common, [al_map[ly]["A_pw"] for ly in common], marker=mk, ls="--", color=col,
                    ms=3.8, lw=0.95, mfc="none", label=rf"Alig. ($\eta={eta:.1f},\,\beta=2.6$)")
            ax.plot(common, [st_map[ly]["A_pw"] for ly in common], marker=mk, ls="-", color=col,
                    ms=3.8, lw=1.15, label=rf"Stag. ($\eta={eta:.1f},\,\beta=2.6$)")
    if b2_rows:
        b2_al = {r["lambda_y"]: r for r in b2_rows if r["curtain_type"] == "aligned"}
        b2_st = {r["lambda_y"]: r for r in b2_rows if r["curtain_type"] == "staggered"}
        cb2 = sorted(set(b2_al.keys()) & set(b2_st.keys()))
        if cb2:
            ax.plot(cb2, [b2_al[ly]["A_pw"] for ly in cb2], marker="s", ls="--", color=C_TEAL,
                    ms=3.6, lw=0.95, mfc="none", label=r"Alig. ($\eta=1.0,\,\beta=2.0$)")
            ax.plot(cb2, [b2_st[ly]["A_pw"] for ly in cb2], marker="s", ls="-", color=C_TEAL,
                    ms=3.6, lw=1.15, label=r"Stag. ($\eta=1.0,\,\beta=2.0$)")
    ax.axvline(6.26, color=C_CHAR, ls=":", lw=0.85, zorder=1)
    ax.axvline(5.04, color=C_TEAL, ls=":", lw=0.75, zorder=1)
    ax.text(6.18, 1.07, r"$\lambda_y^*=6.26$", fontsize=5.3, ha="right", va="bottom", color=C_CHAR,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88))
    ax.text(4.96, 1.88, r"$5.04$", fontsize=5.3, ha="right", va="top", color=C_TEAL,
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.85))
    ax.axhline(1.0, color=C_GREY, ls=":", lw=0.65)
    ax.set_xlabel(r"Lateral pitch $\lambda_y = S_y / R_2$")
    ax.set_ylabel(r"$\mathcal{A}_{\mathrm{curt}} = p_{w,\max} / p_{w,\max}^{(1\mathrm{-row})}$")
    ax.set_ylim(0.95, 2.06)
    ax.legend(frameon=False, fontsize=4.9, ncol=2, loc="lower center",
              bbox_to_anchor=(0.50, 1.01), handletextpad=0.25, columnspacing=0.6)
    panel_label(ax, "($a$)", x=-0.20, y=1.16)

    ax = axes[1]
    ax2 = ax.twinx()
    lns = []
    for eta, col, mk in [(1.0, C_CRIM, "o"), (1.4, C_PURP, "^")]:
        al_map = {r["lambda_y"]: r for r in crows if r["curtain_type"] == "aligned" and abs(r["eta"] - eta) < 0.05}
        st_map = {r["lambda_y"]: r for r in crows if r["curtain_type"] == "staggered" and abs(r["eta"] - eta) < 0.05}
        common = sorted(set(al_map.keys()) & set(st_map.keys()))
        if common:
            x_ms = [st_map[ly]["beta_MS_est"] / st_map[ly]["beta"] for ly in common]
            y_pw = [st_map[ly]["A_pw"] / max(al_map[ly]["A_pw"], 1e-12) for ly in common]
            y_ew = [st_map[ly]["A_Ew"] / max(al_map[ly]["A_Ew"], 1e-12) for ly in common]
            lns += ax.plot(x_ms, y_pw, marker=mk, ls="-", color=col, ms=3.9, lw=1.15,
                           label=rf"$p_{{w,\max}}$ ($\eta={eta:.1f},\,\beta=2.6$)")
            lns += ax2.plot(x_ms, y_ew, marker=mk, ls="--", color=col, mfc="none", ms=3.6, lw=0.85,
                            label=rf"$\mathcal{{E}}_{{w,\mathrm{{exc}}}}$ ($\eta={eta:.1f},\,\beta=2.6$)")
    if b2_rows:
        b2_al = {r["lambda_y"]: r for r in b2_rows if r["curtain_type"] == "aligned"}
        b2_st = {r["lambda_y"]: r for r in b2_rows if r["curtain_type"] == "staggered"}
        cb2 = sorted(set(b2_al.keys()) & set(b2_st.keys()))
        if cb2:
            xb2 = [b2_st[ly]["beta_MS"] / 2.0 for ly in cb2]
            yb2p = [b2_st[ly]["A_pw"] / max(b2_al[ly]["A_pw"], 1e-12) for ly in cb2]
            yb2e = [b2_st[ly]["A_Ew"] / max(b2_al[ly]["A_Ew"], 1e-12) for ly in cb2]
            lns += ax.plot(xb2, yb2p, marker="s", ls="-", color=C_TEAL, ms=3.7, lw=1.15,
                           label=r"$p_{w,\max}$ ($\eta=1.0,\,\beta=2.0$)")
            lns += ax2.plot(xb2, yb2e, marker="s", ls="--", color=C_TEAL, mfc="none", ms=3.5, lw=0.85,
                            label=r"$\mathcal{E}_{w,\mathrm{exc}}$ ($\eta=1.0,\,\beta=2.0$)")
    ax.axvline(1.0, color=C_CHAR, ls=":", lw=0.9, zorder=1)
    ax.axhline(1.0, color=C_GREY, ls="--", lw=0.65, zorder=1)
    ax2.set_yscale("log")
    ax2.set_yticks([2, 10, 50, 300])
    ax2.set_yticklabels(["2", "10", "50", "300"])
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"Confluence ratio $\beta_{\mathrm{MS}} / \beta$")
    ax.set_ylabel(r"$\mathcal{A}_{\mathrm{stag}} / \mathcal{A}_{\mathrm{alig}}$")
    ax2.set_ylabel(r"$\mathcal{E}_{w,\mathrm{exc}}^{\mathrm{stag}} / \mathcal{E}_{w,\mathrm{exc}}^{\mathrm{alig}}$", color=C_CHAR)
    ax2.tick_params(axis="y", labelsize=6.8, direction="in")
    ax.set_ylim(0.98, 1.76)
    ax.legend(lns, [l.get_label() for l in lns], frameon=False, fontsize=4.8, ncol=2,
              loc="lower center", bbox_to_anchor=(0.50, 1.01), handletextpad=0.25, columnspacing=0.6)
    panel_label(ax, "($b$)", x=-0.20, y=1.16)

    fig.subplots_adjust(left=0.105, right=0.895, bottom=0.17, top=0.77, wspace=0.36)
    save_fig(fig, "fig9_curtain_scaling")


def make_fig10():
    """Regime II -> III fine onset cliff (eta) and all-regime gamma_2 gas-stiffness robustness."""
    with open(os.path.join(DATA_DIR, "theory_analysis.json")) as f:
        th = json.load(f)
    with open(os.path.join(DATA_DIR, "gamma2_sensitivity.json")) as f:
        g2d = json.load(f)
    g2_r3 = g2d["rows"]
    g2_r1 = g2d.get("regime1_rows", [])
    g2_r2 = g2d.get("regime2_rows", [])

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.45))

    # (a) Regime II -> III onset cliff (now including eta=1.72!)
    ax = axes[0]
    core = th["core_rows"]
    pts = []
    for eta_t, b_lo, b_hi in [(1.25, 3.3, 4.0), (1.50, 3.3, 4.1), (1.65, 3.3, 3.9), (1.72, 3.5, 4.4), (1.80, 3.5, 4.0)]:
        cand = [r for r in core if abs(r["eta"] - eta_t) < 0.02 and b_lo <= r["beta"] <= b_hi]
        if cand:
            pts.append(max(cand, key=lambda r: r["A_pw"]))
    es = [r["eta"] for r in pts]
    a1s = [r["A_1"] for r in pts]
    ags = [r["A_pw"] for r in pts]
    ax.plot(es, a1s, "s--", color=C_BLUE, mfc="none", ms=4.3, lw=1.1, label=r"Primary $\mathcal{A}_1$")
    ax.plot(es, ags, "o-", color=C_CRIM, ms=4.6, lw=1.25, label=r"Global $\mathcal{A}$")
    ax.axhline(1.0, color=C_CHAR, ls=":", lw=0.75)
    eta_bf = th["fit_params_A2"]["eta_bf"]
    if eta_bf <= 1.85:
        ax.axvline(eta_bf, color=C_OCHR, ls="-.", lw=0.9, label=rf"$\eta_{{\mathrm{{bf}}}}={eta_bf:.2f}$")
    else:
        ax.annotate(rf"$\eta_{{\mathrm{{bf}}}}={eta_bf:.2f}$" "\n(upper bound)",
                    xy=(1.855, 2.25), xytext=(1.63, 2.55),
                    fontsize=5.2, color=C_OCHR, ha="center", va="center",
                    arrowprops=dict(arrowstyle="->", color=C_OCHR, lw=0.75))
    ax.set_xlabel(r"Size ratio $\eta = R_1 / R_2$ ($\beta \approx 3.6$–$4.2$)")
    ax.set_ylabel(r"Amplification factor")
    ax.set_xlim(1.20, 1.86)
    ax.set_ylim(0.15, max(ags) * 1.15)
    ax.legend(frameon=False, fontsize=5.8, loc="upper left")
    panel_label(ax, "($a$)", x=-0.18, y=1.05)

    # (b) All-regime polytropic exponent gamma_2 robustness
    ax = axes[1]
    if g2_r1:
        ax.plot([r["gamma2"] for r in g2_r1], [r["A_pw"] for r in g2_r1], "o-", color=C_CRIM,
                ms=4.2, lw=1.15, label=r"I: Focusing ($\mathcal{A}$)")
    if g2_r2:
        ax.plot([r["gamma2"] for r in g2_r2], [r["A_pw"] for r in g2_r2], "s--", color=C_BLUE,
                mfc="none", ms=4.2, lw=1.1, label=r"II: Shielding ($\mathcal{A}$)")
    ax.plot([r["gamma2"] for r in g2_r3], [r["A_pw"] for r in g2_r3], "^-", color=C_OCHR,
            ms=4.6, lw=1.25, label=r"III: Backfire ($\mathcal{A}$)")
    ax.plot([r["gamma2"] for r in g2_r3], [r["A_1"] for r in g2_r3], "^:", color=C_GREY,
            mfc="none", ms=3.5, lw=0.85, label=r"III: Primary ($\mathcal{A}_1$)")
    ax.axhline(1.0, color=C_CHAR, ls=":", lw=0.75)
    ax.axvline(1.40, color=C_GREY, ls="--", lw=0.6)
    ax.text(1.415, 3.05, "Air\n($1.40$)", fontsize=5.2, color=C_GREY, va="center", ha="left",
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel(r"Gas polytropic exponent $\gamma_2$")
    ax.set_ylabel(r"Amplification factor")
    ax.set_xticks([1.15, 1.25, 1.40, 1.67])
    ax.set_ylim(0.15, max(r["A_pw"] for r in g2_r3) * 1.15)
    ax.legend(frameon=False, fontsize=5.2, loc="upper left")
    panel_label(ax, "($b$)", x=-0.18, y=1.05)

    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.19, top=0.88, wspace=0.28)
    save_fig(fig, "fig7_backfire_robustness")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    make_fig10()
    print("All 10 publication figures generated cleanly!")


if __name__ == "__main__":
    main()
