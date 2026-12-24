# PRESAGE: Forecasting the Effects of Tabular Data Cleaning for Classification

**PVLDB, Vol. 20, No. 1 (2027)**  
*Nanpu Guo, Dongjie Wang, Jingcai Guo, Xiao Luo, Wei Fan, and Yanjie Fu*

---

## Overview

Choosing a cleaning edit for tabular classification can require many downstream refits, and dirty validation can favor edits that harm performance on clean data. **PRESAGE** learns **paired utility** ($\Delta u_i = u(D'_i) - u(D)$) relative to the same unedited baseline from synthetic edit previews and adapts on disjoint development tables.

This repository contains the **model architecture, core editing/calibration code, evaluation scripts, locked split manifests, and final experimental data** accompanying the PVLDB 2027 submission.

### Architecture Highlights (17.43M-Parameter Backbone)
- **Prioritized Local Crop & Full-Table Summaries**: `128 × 12` crop (`11` features + target, `7` channels) paired with `32`-dim table-wide and pool-relative summary statistics (`192`-dim projection).
- **Change-Aware Axial Encoder**: `d = 384`, `6` pre-norm axial attention blocks (`8` heads, FFN `1,536`, dropout `0.1`), dual pooling over all valid cells and edited/deleted cells, plus an auxiliary cell-level repair head.
- **Cross-Candidate Scoring & Quantiles**: `2` pre-norm cross-candidate self-attention blocks predicting `7` conditional utility quantiles (`Δû_i`, lower/upper tails `q̂_lo,i`, `q̂_hi,i`).
- **CQR-Style Calibration & Screening (`PRESAGE+`)**: 5-fold source-table ensemble producing out-of-fold residuals for interval scaling ($\alpha = 0.10$, $\rho_{\min} = 0.70$, harm $< -10^{-6}$) before budgeted dirty-validation verification with the unedited table (`O9`) as fallback.

---

## Repository Structure

```text
PRESAGE-VLDB2027/
├── src/                        # Core framework & model architecture
│   ├── wm/                     # Change-aware axial encoder & cross-candidate quantile scorer
│   ├── ops/                    # Candidate edit families (O1–O9) with reversible change logs
│   ├── prior/                  # Synthetic SCM prior generator & OpenML/OULAD benchmark builder
│   ├── decide/                 # CQR-style calibration, screening & budgeted selection
│   └── tests/                  # Unit tests (operations rollback & conformal decision logic)
├── experiments/
│   ├── synthetic/              # Paired synthetic pretraining & boundary diagnostics
│   └── real_world/             # Held-out evaluation, baselines, VLDB unified/timing/sensitivity scripts
├── protocol/                   # Locked 10-Dev / 20-Test split manifests & dataset audits
├── results/
│   ├── statistics/             # Final JSON outputs backing all tables and figures
│   ├── tables/                 # Summary Markdown tables
│   └── figures/                # Final camera-ready PDF/PNG figures (Figs. 1–5)
├── DATASET_CARD.md             # Dataset composition, splits & licenses
├── REPRODUCE.md                # Reproduction instructions
├── requirements.txt            # Python dependencies
└── LICENSE                     # MIT License
```

---

## Summary of Final Results (20 Locked Test Source Tables)

### Utility Ranking & Sign Discrimination (Table 5)
Spearman pairs report **Full / O8-free** pools.

| Method | Params | Refits | XGBoost Spearman | XGBoost Acc / Bal.Acc | TabICLv2 Spearman | TabICLv2 Acc / Bal.Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Change-Log Heuristic | – | 0 | `.252 / .269` | – | `.166 / .163` | – |
| Exhaustive Dirty Val. | – | Up to 33 | `.291 / .278` | `60.68 / 56.37%` | `.245 / .249` | `57.09 / 52.97%` |
| Qwen2.5-3B-Instruct | 3,000M | 0 | `0.0832` | `46.92% / –` | `0.0217` | `46.85% / –` |
| Importance and Dirtiness | – | 1× | `0.0925` | `46.79% / –` | `0.0347` | `47.51% / –` |
| Absolute-AUC Diff., 24k | 14.4M | 0 | `0.1706 ± .015` | `63.41% / –` | `0.0687 ± .021` | `57.01% / –` |
| TabICLv2 Embedding, ZS | 3.7M | 0 | `0.2047 ± .029` | – | `0.1082 ± .022` | – |
| TabICLv2 Embedding, FT | 3.7M | 0 | `0.1888 ± .023` | `59.71% / –` | `0.0584 ± .059` | `54.13% / –` |
| PRESAGE (Zero-Shot) | 17.4M | 0 | `0.2100 ± .031` | `59.32% / –` | `0.0971 ± .019` | `54.41% / –` |
| **PRESAGE (Single)** | 17.4M | 0 | **`.284 / .285`** | `63.51 / 52.75%` | **`.200 / .235`** | `57.85 / 51.42%` |
| **PRESAGE+ (5-Fold)** | 5×17.4M | 0 | **`.282 / .292`** | `63.77 / 52.18%` | **`.191 / .213`** | `58.48 / 51.82%` |

### CQR-Style 90% Coverage & Screening (Table 6)

| Pool / Learner | Raw | CQR | 1-Fold | Retain | ΔHarm |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost (Full) | 76.0% | 80.4% | 80.0% | 75.2% | −6.25 pp |
| XGBoost (O8-free) | 76.9% | 81.1% | 80.7% | 74.1% | −7.22 pp |
| TabICLv2 (Full) | 85.8% | 87.9% | 87.3% | 77.4% | −4.90 pp |
| TabICLv2 (O8-free) | 84.8% | 86.5% | 86.0% | 77.7% | −5.25 pp |

### Latency–Utility Tradeoff (Table 8, Full Pool, RTX 4090)

| Policy | Refit (s) | Total (s) | Speedup | ΔAUC (×10⁻⁴) |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost Exhaustive 33× Dirty Val. | 29.41 | 29.41 | 1.00× | +23.17 |
| XGBoost PRESAGE+ B=5 (Supplied) | 4.61 | 6.10 | **4.82×** | +4.02 |
| XGBoost PRESAGE+ B=5 (On-the-Fly) | 4.61 | 37.75 | 0.78× | +4.02 |
| TabICLv2 Exhaustive 33× Dirty Val. | 97.29 | 97.29 | 1.00× | −16.44 |
| TabICLv2 PRESAGE+ B=5 (Supplied) | 16.78 | 18.27 | **5.33×** | −0.10 |
| TabICLv2 PRESAGE+ B=5 (On-the-Fly) | 16.78 | 49.92 | 1.95× | −0.10 |

Raw JSON files for all experiments (including controlled ablations, budget replay, fallback sensitivity, aligned timing, and natural-error Raha/Baran cell transfer) are in [`results/statistics/`](results/statistics/).

---

## Quick Start

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -v src/tests/test_ops.py src/tests/test_decide.py
```

See [`REPRODUCE.md`](REPRODUCE.md) for reproduction commands and [`protocol/`](protocol/) for the frozen split manifest and dataset audits.

---

## License

Released under the [MIT License](LICENSE).
