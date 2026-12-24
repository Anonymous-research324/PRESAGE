# Final Summary Tables — PRESAGE (PVLDB 2027)

All values below correspond directly to the final manuscript (*PRESAGE: Forecasting the Effects of Tabular Data Cleaning for Classification*, PVLDB Vol. 20, No. 1, 2027) and are backed by the JSON files in `results/statistics/`.

- **Frozen Protocol SHA-256**: `be30f4ca6426d918505ea640c9797de9afc929fed07666895b4fdd23e18dbbb7`
- **Locked Split SHA-256**: `d6e52f3cf3e4aa83d424b7529b1beb9a99ecf6c256219929e582e7d01d1ce272`
- **Fixed Seeds**: `[42, 1024, 2025, 3407, 7777]`

## Table 4: Controlled Component Ablation (20 Held-Out Source Tables)

| Ablation Variant (96k Pretrained) | XGBoost Spearman | TabICLv2 Spearman |
| :--- | :---: | :---: |
| Full PRESAGE | **0.2733 ± .007** | 0.1581 ± .023 |
| w/o Sign Loss | 0.2706 ± .010 | 0.1634 ± .024 |
| w/o Cross-Candidate Attn. | 0.2464 ± .021 | **0.1709 ± .048** |
| No Rank/Sign Losses | 0.2329 ± .013 | 0.1051 ± .019 |
| w/o Pool-Relative Stats | 0.2154 ± .017 | 0.1596 ± .027 |
| w/o All Summary Stats | 0.2057 ± .027 | 0.1127 ± .041 |

## Table 5: Utility Ranking & Sign Discrimination (Full / O8-free)

| Method | Params | Refits | XGBoost Spearman | XGBoost Acc / Bal.Acc | XGBoost AUROC | TabICLv2 Spearman | TabICLv2 Acc / Bal.Acc | TabICLv2 AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Change-Log Heuristic | – | 0 | .252 / .269 | – | – | .166 / .163 | – | – |
| Exhaustive Dirty Val. | – | Up to 33 | .291 / .278 | 60.68 / 56.37% | 0.586 | .245 / .249 | 57.09 / 52.97% | 0.584 |
| Qwen2.5-3B-Instruct | 3,000M | 0 | 0.0832 | 46.92% / – | – | 0.0217 | 46.85% / – | – |
| Importance and Dirtiness | – | 1× | 0.0925 | 46.79% / – | – | 0.0347 | 47.51% / – | – |
| Absolute-AUC Diff., 24k | 14.4M | 0 | 0.1706 ± .015 | 63.41% / – | – | 0.0687 ± .021 | 57.01% / – | – |
| TabICLv2 Embedding, ZS | 3.7M | 0 | 0.2047 ± .029 | – | – | 0.1082 ± .022 | – | – |
| TabICLv2 Embedding, FT | 3.7M | 0 | 0.1888 ± .023 | 59.71% / – | – | 0.0584 ± .059 | 54.13% / – | – |
| PRESAGE (Zero-Shot) | 17.4M | 0 | 0.2100 ± .031 | 59.32% / – | – | 0.0971 ± .019 | 54.41% / – | – |
| **PRESAGE (Single)** | 17.4M | 0 | .284 / .285 | 63.51 / 52.75% | 0.577 | .200 / .235 | 57.85 / 51.42% | 0.563 |
| **PRESAGE+ (5-Fold)** | 5×17.4M | 0 | .282 / .292 | 63.77 / 52.18% | 0.575 | .191 / .213 | 58.48 / 51.82% | 0.562 |

## Table 6: CQR-Style 90% Coverage & Lower-Bound Harm Screening

| Pool / Learner | Raw | CQR | 1-Fold | Retain | ΔHarm |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost (Full) | 76.0% | 80.4% | 80.0% | 75.2% | −6.25 pp |
| XGBoost (O8-free) | 76.9% | 81.1% | 80.7% | 74.1% | −7.22 pp |
| TabICLv2 (Full) | 85.8% | 87.9% | 87.3% | 77.4% | −4.90 pp |
| TabICLv2 (O8-free) | 84.8% | 86.5% | 86.0% | 77.7% | −5.25 pp |

## Table 8: Full-Pool Latency & Clean-Test ΔAUC (×10⁻⁴, RTX 4090)

| Policy | Refit (s) | Total (s) | Speedup | ΔAUC |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost Exhaustive 33× Dirty Val. | 29.41 | 29.41 | 1.00× | +23.17 |
| XGBoost PRESAGE+ B=5 (Supplied) | 4.61 | 6.10 | **4.82×** | +4.02 |
| XGBoost PRESAGE+ B=5 (On-the-Fly) | 4.61 | 37.75 | 0.78× | +4.02 |
| TabICLv2 Exhaustive 33× Dirty Val. | 97.29 | 97.29 | 1.00× | −16.44 |
| TabICLv2 PRESAGE+ B=5 (Supplied) | 16.78 | 18.27 | **5.33×** | −0.10 |
| TabICLv2 PRESAGE+ B=5 (On-the-Fly) | 16.78 | 49.92 | 1.95× | −0.10 |

## Table 9: Natural-Error Cell Transfer (Raha / Baran, 5 Datasets)

| Dataset | Repair rank SD | n_harm Spearman | AUROC SD |
| :--- | :---: | :---: | :---: |
| Hospital | 0.058 | 0.496 | 0.147 |
| Flights | 0.103 | 0.311 | 0.173 |
| Beers | 0.023 | 0.356 | 0.068 |
| Movies | 0.063 | 0.303 | 0.139 |
| Rayyan | 0.041 | 0.396 | 0.192 |
