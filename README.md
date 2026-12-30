# SPARNet: Polarity-Decoupled Spatio-Temporal Graph Learning with Panic Isolation for Cross-Stock Return Forecasting

Official code and verified out-of-sample result archives accompanying the manuscript **Polarity-Decoupled Spatio-Temporal Graph Learning with Panic Isolation for Cross-Stock Return Forecasting** (by Lutao Zheng, Jingjing Su, Guanjun Liu, and MengChu Zhou).

<p align="center">
  <img src="figures/fig4_architecture.png" width="96%" alt="SPARNet Architecture"/>
</p>

## Overview

Prevailing financial spatio-temporal graph neural networks (STGNNs) enforce **sign-symmetric shock propagation** along every directed edge $(j \to i)$, routing positive and negative peer innovations through identical factor residuals, lag windows, and aggregation gates. In non-stationary markets, shock polarity creates a structural signal-versus-noise conflict that we formalize as the **downside propagation paradox**:

- **Calm regimes (Microeconomic friction):** Short-sale constraints and delayed adverse disclosures cause firm-specific bad news to diffuse across peers far more slowly than good news ($5.1\times$ slower on CSI 500: $7.22$ vs. $1.42$ days, $p < 0.0001$), leaving richer multi-day predictive utility.
- **Market selloffs (Macroeconomic tail co-movement):** Left-tail correlation surges push downside market betas above normal-regime betas ($\beta_j^- > \bar{\beta}_j$), leaking unremoved crash drawdown into symmetric factor residuals and turning indiscriminate downside propagation into shared panic noise.

**SPARNet** (*Semi-beta Polarity-Asymmetric Relational Network*) resolves both failure modes in strictly non-anticipative ($\mathcal{F}_t$-measurable) $\mathcal{O}(N_t K^2)$ per-day online inference time (linear $\mathcal{O}(N_t)$ for fixed degree $K=20$) across four tightly integrated modules:

1. **M1 — Reference Backbone & Single-Intercept CSBO:** A graph-free 2-layer LSTM reference encoder ($\hat{y}_{i,t}^{0,H}$ over $L_{\mathrm{in}}=32$ days, $d_x=16$, $d_u=8$, $\mathbf{m}_t \in \mathbb{R}^{11}$; plug-in replaceable by TCN, Graph WaveNet, or MASTER) paired with single-intercept Causal Shrinkage Semi-Beta Orthogonalization over 4D demeaned factors `[Mkt, SMB, HML, MOM]` using Proposition 4's tuning-free adaptive shrinkage weight $\hat{\lambda}_{i,t-1}^*$ and disjoint polarity split ($u_{j,t}^+ u_{j,t}^- \equiv 0$).
2. **M2 — Dual-Polarity Graph Encoder (DPGE):** Decouples upside ($\mathcal{P}^+$, $D_+=5$ days) and friction-conditioned downside ($\mathcal{P}^-$, $D_-=15$ days) zero-bias multi-scale causal 1D convolutional channels ($\mathbb{C}_k^p$ plus 3 window means) incorporating 5D target short-sale frictions $f_{i,t}^{\mathrm{fric}}$ and 4D edge attributes $e_{j \to i,t}$.
3. **M3 — Selective Panic-Isolated Gate (SPIG) & Gershgorin 5-Step PGD:** Computes an exact $\mathcal{O}(N_t)$ 3D left-tail stress vector $C_t^{\mathrm{tail}}$, applies a Proposition 3-motivated variance-ratio abstention gate with downside tail-drift penalty $\beta_{\mathrm{tail}}\hat{\sigma}_{\mathrm{leak}}^2$ (enforcing exact zero abstention under severe selloffs), and runs 5 unrolled Gershgorin-stabilized projected gradient descent steps ($K_{\mathrm{ref}} = 1.25$) to guarantee monotone descent and suppress peer redundancy.
4. **M4 — Purged Cross-Fitting & Multi-Task Supervision (Training Only):** Generates strictly out-of-fold single-edge utility targets $d_{j \to i,t}^{p,H}$ under double-sided 22-day embargoes to supervise heavy-tailed Student-$t_5$ utility heads without look-ahead leakage.

---

## Repository Structure

```text
.
├── src/
│   ├── 00_fetch_ashare.py              # Baostock A-share OHLCV, industry metadata, historical PIT CSI 300/500/1000
│   ├── 00b_fetch_sp500.py              # Split-adjusted U.S. S&P 500 equity series & Kenneth French FF5 factors
│   ├── 01_build_sparnet_data.py        # Historical SSE/SZSE Rongzi Rongquan snapshots, 120d single-intercept CSBO (adaptive λ*), f_fric, O(N_t) C_tail
│   ├── 02_empirical_diagnostics.py     # Section 3 model-free shock-polarity diagnostics & Section 6.4 Table 4 two-way FE panel regressions
│   ├── 03_sparnet_models.py            # SPARNet (M1–M4, Gershgorin PGD) + 16 baselines + 11 ablations + 4 plug-in backbone wrappers
│   ├── 04_run_sparnet_suite.py         # Strictly purged (22-day double-sided embargo) quarterly walk-forward engine (2018–2025) & limit-lock portfolio evaluator
│   └── 05_aggregate_audit_and_case.py  # Multi-market statistical aggregation (Newey–West HAC, Holm–Bonferroni, DM, Ledoit–Wolf) & held-out case extraction
├── scripts/
│   ├── render_figures.py               # Regenerates all 8 manuscript & supplementary figures (Figs. 1–6, S1–S2) directly from results/
│   └── emit_latex_tables.py            # Reproduces summary metrics and LaTeX tables directly from results/sparnet_master_results.json
├── results/
│   ├── sparnet_master_results.json     # Verified 4-market main, ablation, plug-in, sensitivity, FE regression, and wealth-curve archive
│   ├── dataset_summary.json            # Point-in-time universe metadata across CSI 300, CSI 500, CSI 1000, and S&P 500
│   ├── sec3_and_table6_diagnostics.json# Pre-modeling shock-polarity diagnostics & Table 4 two-way FE regressions (N = 344,651)
│   └── csi1000_fair_scaling_benchmark.json # Isolated single-GPU CSI 1000 runtime & peak memory benchmark (Table 6)
├── figures/                            # High-resolution 600-DPI manuscript & supplementary figures (Figs. 1–6, S1–S2)
├── run_full_suite.sh                   # End-to-end 4-market + ablation + plug-in walk-forward replication script
├── requirements.txt
└── LICENSE
```

---

## Quick Verification & Figure Reproduction (No GPU Required)

All summary tables, statistical diagnostics, and publication figures (`fig1_concept` through `fig8_case_study`) can be reproduced locally in seconds directly from the verified archives in `results/`:

```bash
pip install -r requirements.txt
python scripts/render_figures.py
python scripts/emit_latex_tables.py
```

## Full Walk-Forward Replication Protocol

> **Note on Financial Data Licensing:** Raw historical price bars, point-in-time index rosters, and CSRC *Rongzi Rongquan* margin short-selling histories are retrieved directly via public APIs ([Baostock](http://baostock.com/), [AkShare](https://akshare.akfamily.xyz/), Yahoo Finance, and the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)) rather than redistributed as bulk proprietary files.

1. **Fetch raw equity and factor series:**
   ```bash
   python src/00_fetch_ashare.py
   python src/00b_fetch_sp500.py
   ```
2. **Construct strictly causal CSBO tensors, friction vectors, and pre-modeling diagnostics:**
   ```bash
   python src/01_build_sparnet_data.py
   python src/02_empirical_diagnostics.py
   ```
3. **Run the full 4-market walk-forward benchmark, ablations, plug-in transfers, and sensitivity sweeps (32 quarterly refits, 2018 Q1–2025 Q4, 3 seeds):**
   ```bash
   bash run_full_suite.sh
   ```

All experiments were executed on a single NVIDIA DGX Spark (GB10 Grace Blackwell Superchip, 121 GiB unified memory) using `bfloat16` mixed precision.

---

## Key Verified Out-of-Sample Results (2018–2025, 3-Seed Mean)

- **Multi-Market Return Forecasting (Table 2, $H=20$ days):** Achieves the highest Rank IC across all three Chinese A-share universes (**CSI 300:** `0.044`, **CSI 500:** `0.069`, **CSI 1000:** `0.131`), highest Pearson IC on **S&P 500** (`0.037`), and highest 4-market average RICIR (`0.48`) across all 17 compared methods.
- **Net-of-Cost Portfolio & Downside Protection (Table 3 & Table S3, $M_{\mathrm{reb}}=95$ months):** Across the uniform 10-model comparison set, wins **19 of 27** overall metric columns (**24 of 27** among neural/graph models) across CSI 500 (`7.82%` Net CAGR, `0.34` Net Sharpe, `+0.57` LS Sharpe, `-28.34%` Max DD), CSI 1000 (`35.35%` Net CAGR, `1.18` Net Sharpe, `2.64` Sortino, `-26.20%` neural/graph Max DD), and S&P 500 (`23.89%` Net CAGR, `0.94` Net Sharpe, `+0.82` LS Sharpe, `+10.92%` net FF5 Alpha at $t=3.56$, lowest `35.1%` turnover), while delivering CSI 300's lowest Max DD (`-40.29%`) and sole positive LS Sharpe (`+0.03`) within that uniform comparison set.
- **Econometric Mechanism & Controlled Ablations (Tables 4–5, Figs. 5–6):** Two-way FE panel regressions across $N = 344{,}651$ OOS peer-shock events confirm a highly significant downside short-sale friction interaction ($\beta_2 = +0.3566^{**}$, $p = 0.0043$ on staggered A-share *Rongzi Rongquan* transitions) with a null upside falsification test ($p \ge 0.15$). Downside abstention rises organically from `27.6%–33.6%` in calm Q1–Q3 to `73.0%` in panic Q5; full SPARNet achieves the strongest cross-market balance across CSI 500 LS Sharpe (`+0.568`), S&P 500 Net Sharpe (`0.939`), and CSI 1000 Rank IC (`0.1312`), and pure Stage-2 plug-in attachment beats every native backbone and `+ SPAR-Sym` across LSTM, TCN, Graph WaveNet, and MASTER.
- **Polynomial Complexity / Linear $\mathcal{O}(N_t)$ Fixed-$K$ Online Inference (Table 6, CSI 1000 2023 Q1 snapshot $N_t = 832$, $L_{\mathrm{in}} = 32$):** Trains in `0.92 s/epoch` with `1.34 ms/day` online inference (`4.46 GB` peak memory), faster than both MASTER (`1.28 s`, `2.29 ms`) and RDST (`1.38 s`, `2.40 ms`).

## Citation

If you find this code or framework useful in your research, please cite:

```bibtex
@misc{zheng2026sparnet,
  title={Polarity-Decoupled Spatio-Temporal Graph Learning with Panic Isolation for Cross-Stock Return Forecasting},
  author={Zheng, Lutao and Su, Jingjing and Liu, Guanjun and Zhou, MengChu},
  year={2026},
  note={Manuscript under review}
}
```
