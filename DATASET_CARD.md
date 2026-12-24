# Dataset Card: PRESAGE Tabular Data Cleaning Utility Benchmark

- **Paper**: *PRESAGE: Forecasting the Effects of Tabular Data Cleaning for Classification* (PVLDB, Vol. 20, No. 1, 2027)
- **Split Hash (SHA-256)**: `d6e52f3cf3e4aa83d424b7529b1beb9a99ecf6c256219929e582e7d01d1ce272`
- **Protocol Hash (SHA-256)**: `be30f4ca6426d918505ea640c9797de9afc929fed07666895b4fdd23e18dbbb7`

## 1. Synthetic Pretraining Prior
- Generated from randomized tabular structural causal models (SCMs) with mixed numerical/categorical features, binary or multiclass targets, controlled corruptions (MCAR/MAR/MNAR missingness, numeric outliers, duplicates, format/unit noise), and candidate edit families `O1–O9`.
- **96,000 paired edits from 8,000 SCMs** (`build_and_train_wm_v4.py`), with functional-dependency repair (`O5`) and label repair (`O7`) held out from synthetic pretraining to test unseen-operator generalization.

## 2. Main Real-World Classification Benchmark (30 Source Tables)
- **29 tables** from OpenML-CC18 (Suite 99; full audit in `protocol/openml_cc18_audit_72.json`).
- **1 table** from OULAD (UCI ML Repository ID 349; Kuzilek et al., *Scientific Data* 2017, CC BY 4.0; audit in `protocol/oulad_audit.json`).
- **Locked Split (`protocol/t5_split_manifest.json`)**:
  - **10 Development Tables**: Used for adaptation, loss-weight checks, and 5-fold out-of-fold CQR calibration.
  - **20 Locked Test Tables** (including OULAD): Held out from tuning (3 corruption configs × candidate pool = **1,976** test candidate records).
- **Downstream Learners**: Native-NaN XGBoost (`40` trees, depth `4`) and TabICLv2 (`2` ensemble members, `1,500`-row context cap).

## 3. Natural-Error Cell-Level Benchmark (5 Tables)
- Official **Raha / Baran** benchmark tables (`Hospital`, `Flights`, `Beers`, `Rayyan`, `Movies`) with aligned ground-truth cells, evaluated zero-shot for per-cell repair probability (`p_fix` AUROC) and repair/harm count ranking (`n_fix`, `n_harm` Spearman).
