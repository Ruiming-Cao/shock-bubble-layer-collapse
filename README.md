# Shielding-to-Focusing Transition in Shock-Induced Collapse of Near-Wall Cavitation Bubble Layers

Complete reproducible research archive containing the double-precision compressible multiphase Euler solvers (CPU C++17 and CUDA FP64), verified simulation datasets, analytical wave--collapse synchronisation model, publication figure scripts, and standalone LaTeX manuscript and supplementary material.

---

## Overview and Main Findings

We combine double-precision (FP64) five-equation compressible multiphase Euler simulations (WENO5-Z/HLLC/SSP-RK3, stiffened-gas EOS, CUDA GPU) with an analytical wave--collapse synchronisation framework across axisymmetric tandem bubble pairs and two-dimensional periodic curtains ($p_s/p_0 = 353$, $\gamma_w = 1.50$ baseline):

1. **Three dynamical regimes in axisymmetric tandem collapse ($44$ core runs at $N_R = 32$, high-resolution flagships at $N_R = 64$):**
   - **Regime I — Primary cascade focusing** ($\eta \lesssim 1.1$, synchronisation number $\Theta \lesssim 1.15$): Bubble 1's collapse blast overtakes Bubble 2 during final involution, amplifying peak wall pressure to $\mathcal{A} = 2.105$ ($839.9\,$MPa at $N_R=32$; $1236.7\,$MPa, $\mathcal{A} = 2.074$ at $N_R=64$) and doubling area-integrated excess erosion energy.
   - **Regime II — Optimal acoustic shielding window** ($1.2 \lesssim \eta \lesssim 1.6$): Desynchronised Bubble 1 casts a pressure-release wake that suppresses peak wall loading to $\mathcal{A} = 0.537$ at $\gamma_w = 1.50$ ($266.3\,$MPa, $\mathcal{A} = 0.447$ at $N_R=64$) and $\mathcal{A} = 0.289$ ($-71.1\%$) at $\gamma_w = 1.15$.
   - **Regime III — Giant-bubble shielding backfire** ($\eta \gtrsim 1.65$): Primary collapse is strongly shielded ($\mathcal{A}_1 = 0.398$--$0.809$), yet Bubble 1's $\eta^3$-scaled energy drives a delayed rebound-synchronised collapse surging through $\mathcal{A} = 1.019$ ($\eta=1.65$), $1.643$ ($\eta=1.72$), and $3.786$ ($\eta=1.80$, $1510.7\,$MPa at $N_R=32$; $912.0\,$MPa, $\mathcal{A} = 1.530$ at $N_R=64$). All-regime gas-stiffness tests ($\gamma_2 \in [1.15, 1.67]$) confirm that Regime II shielding holds across all gases while backfire persists across non-condensable gases (peaking at air, $\gamma_2 = 1.40$) and drops to a lower normalised ratio ($0.452$) only for softened vapour-like gas ($\gamma_2 = 1.15$).
2. **Wave--collapse synchronisation model:** The full ten-parameter reduced-order model reproduces $R^2(\mathcal{A}_1) = 0.9573$ and $R^2(\mathcal{A}) = 0.8908$, achieving $96.7\%$ decisive accuracy ($29/30$ for $|\mathcal{A}-1| > 0.07$), $93.3\%$ out-of-sample primary accuracy ($14/15$), and $86.7\%$ three-regime accuracy ($13/15$) across $15$ sensitivity runs ($\gamma_w \in \{1.15, 2.20\}$, $p_s/p_0 \in \{150, 710\}$). A parsimonious seven-parameter variant yields $R^2(\mathcal{A}_1) = 0.8767$, $R^2(\mathcal{A}) = 0.8585$, and stratified six-fold cross-validation $R^2 = 0.041$ (vs.\ $0.033$ for the full model).
3. **Topological contrast in 2D periodic curtains of identical void fraction ($22$ clean runs at $\beta=2.6, N_R=24$; $8$ at $\beta=2.0, N_R=24$; three-level grid convergence at $\lambda_y=6.5$):** A Huygens-wavelet confluence scaling $\lambda_y^* = \eta + 2\beta\tan\theta_d$ predicts peak staggered-to-aligned contrast near $\lambda_y^* = 6.26$ ($\eta = 1.0, \beta = 2.6$) and $5.04$ ($\beta = 2.0$). At $\lambda_y = 6.5, \beta = 2.6$, staggered curtains exceed aligned ones by $+31.2\%$ ($\eta=1.0$) to $+39.8\%$ ($\eta=1.4$) at $N_R=24$, $+61.0\%$ at $N_R=36$, and $+76.3\%$ ($225.4$ vs.\ $127.9\,$MPa) at $N_R=48$, with grid-invariant excess-energy contrast ($6.17$--$6.80\times$). At $\beta = 2.0$, contrast climbs to $+67.7\%$ at $\lambda_y = 6.5$.

---

## Prerequisites

- **C++ compiler:** GCC $\ge 11$ (`g++`) with OpenMP support.
- **CUDA toolkit & GPU (optional, only for re-running simulations):** CUDA $\ge 12$ (`nvcc`) and an NVIDIA GPU supporting FP64 (reference runs executed on an RTX 3050, `sm_86`, 8 GB VRAM).
- **Python environment:** Python $3.10+$ with packages listed in `requirements.txt` (`numpy`, `scipy`, `matplotlib`).
- **LaTeX engine:** `tectonic` (recommended) or any standard LaTeX + BibTeX distribution (`pdflatex`/`xelatex` + `bibtex`).

> **Environment note (`LD_LIBRARY_PATH`):** On systems where a Conda or CUDA `LD_LIBRARY_PATH` conflicts with system libraries or `tectonic`, invoke Python and Tectonic with `env -u LD_LIBRARY_PATH` (handled automatically inside `reproduce_all.sh` and the Python orchestrators).

---

## Directory Layout

```text
shock-bubble-layer-collapse/
├── LICENSE                            # MIT License (code)
├── README.md                          # This guide
├── requirements.txt                   # Python dependencies
├── reproduce_all.sh                   # End-to-end modular reproduction pipeline
├── src/
│   ├── Makefile                       # Build rules for the CPU solver
│   ├── solver.cpp                     # CPU C++17 5-eq WENO5-Z/HLLC/SSP-RK3 solver
│   ├── solver_gpu.cu                  # CUDA FP64 SoA mirror (adds --gamma2 support)
│   ├── validation.py                  # Verification benchmarks B1–B4 & Richardson/GCI
│   ├── run_campaigns.py               # Orchestrator for Campaigns A, B, and C
│   ├── run_supplemental.py            # Supplemental GPU suites (eta=1.72, gamma_2, beta=2.0, curtain grid)
│   ├── run_flagships.py               # 6 high-res GPU flagships with snapshots and x–t histories
│   ├── verify_results.py              # Post-run QA auditor (NaN, boundedness, late-peak checks)
│   ├── theory_analysis.py             # Synchronisation number & 3-regime model fitting
│   ├── build_supplementary_tables.py  # Generates manuscript/supp_tables.tex from JSON
│   └── generate_figures.py            # Generates Figures 1–10 (PDF & 300-DPI PNG)
├── data/                              # Complete raw simulation archives (~320 MB)
│   ├── validation/                    # B1–B4 outputs, Keller–Miksis ODE, curtain grid convergence
│   ├── campaign_a/                    # 9 single-bubble baseline runs (N_R=48)
│   ├── campaign_a_results.json
│   ├── campaign_b/                    # 64 axisymmetric runs (5 refs, 44 core, 15 OOS; N_R=32)
│   ├── campaign_b_results.json
│   ├── campaign_c/                    # 22 2D periodic curtain runs (beta=2.6, N_R=24)
│   ├── campaign_c_results.json
│   ├── curtain_beta2/                 # 8 2D periodic curtain runs (beta=2.0, N_R=24)
│   ├── curtain_beta2_results.json
│   ├── gamma2_sensitivity/            # 10 paired runs (Regimes I–III, gamma_2 in {1.15, 1.25, 1.67})
│   ├── gamma2_sensitivity.json
│   ├── flagships/                     # 6 high-res runs + binary snapshots/x–t + flagships_meta.json
│   └── theory_analysis.json           # Fitted parameters, CV/OOS metrics, curtain scaling
└── manuscript/
    ├── main.tex / main.pdf            # Standalone LaTeX manuscript (standard article class)
    ├── supplementary.tex / .pdf       # Supplementary Material, data dictionary, QA summary
    ├── supp_tables.tex                # Auto-generated LaTeX data tables
    ├── references.bib                 # Verified bibliography (56 entries)
    └── figures/                       # fig1_schematic through fig10_erosion_metrics (.pdf/.png)
```

---

## Quick Reproduction

### Regenerate analysis, tables, figures, and PDFs (no GPU required, ~2 minutes)

Because all raw simulation datasets are included under `data/`, anyone can deterministically reproduce all fitted parameters, supplementary tables, all 10 figures, and both compiled PDFs directly:

```bash
pip install -r requirements.txt
chmod +x reproduce_all.sh
./reproduce_all.sh --theory --figures --manuscript
```

### Full reproduction from scratch (requires CUDA GPU)

```bash
./reproduce_all.sh --build         # Compile CPU and CUDA FP64 solvers
./reproduce_all.sh --validate      # Run verification benchmarks B1–B4
./reproduce_all.sh --campaigns     # Run Campaigns A, B, C on GPU + QA check
./reproduce_all.sh --supplemental  # Run eta=1.72, gamma_2, beta=2.0, curtain-grid suites
./reproduce_all.sh --flagships     # Run 6 high-resolution GPU flagship simulations
./reproduce_all.sh --theory        # Fit 3-regime model & rebuild supp_tables.tex
./reproduce_all.sh --figures       # Regenerate Figures 1–10 (PDF/PNG)
./reproduce_all.sh --manuscript    # Compile main.pdf and supplementary.pdf
```

You can also run everything end-to-end with `./reproduce_all.sh --all`, and override toolchain paths via environment variables (e.g., `CXX=g++ NVCC=nvcc CUDA_ARCH=sm_86 PYTHON=python3 TECTONIC=tectonic`).

> **Binary data formats:** Per-run `summary.json`, `time_series.csv`, `wall_profile.csv`, and flagship binary files (`snap_XXX.bin`, `axis_wall_hist.bin`) are documented field-by-field in the Data Dictionary of `manuscript/supplementary.pdf`.

---

## Acknowledgements and Licensing

- **Code:** Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Datasets, figures, and manuscript text:** Shared under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Literature metadata:** Bibliographic metadata and preprint records consulted during the literature survey were accessed via [OpenAlex](https://help.openalex.org/) (CC0 1.0 metadata) and [arXiv](https://info.arxiv.org/help/api/index.html) (preprint copyrights remain with their respective authors).
