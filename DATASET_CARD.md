# Dataset Card: PRESAGE Tabular Data Operation Consequence Benchmark

- **Split Hash (SHA-256)**: `d6e52f3cf3e4aa83d424b7529b1beb9a99ecf6c256219929e582e7d01d1ce272`
- **Protocol Hash (SHA-256)**: `be30f4ca6426d918505ea640c9797de9afc929fed07666895b4fdd23e18dbbb7`

## 1. Synthetic Pretraining Prior
- Generated via randomized Structural Causal Models (SCMs) -> controlled corruption mechanisms (MCAR/MAR/MNAR missingness, numerical outliers, duplicates, format/unit noise, FD violations, label noise) -> unified operations `O1–O9` -> ground-truth clean-test consequence evaluation.
- Scale: **96,000** paired operation-consequence samples (`wm_v4`), with `O5` (FD repair) and `O7` (label repair) strictly held out during pretraining to test unseen-operation generalization.

## 2. Main Real-World Classification Benchmark (30 Tables)
- **29 tables** from OpenML-CC18 (Suite 99; full audit in `protocol/openml_cc18_audit_72.json`).
- **1 real education table** from OULAD (UCI ML Repository ID 349; Kuzilek et al., *Scientific Data* 2017, CC BY 4.0; 32,593 students, 7 courses, 22 presentations; audit in `protocol/oulad_audit.json`).
- **Locked Split (`protocol/t5_split_manifest.json`)**:
  - **10 Validation Tables**: Used exclusively for lightweight fine-tuning, hyperparameter selection, and Split CQR conformal calibration.
  - **20 Locked Test Tables** (including OULAD): Evaluated once under the frozen protocol (3 corruption configs × 33 candidate operations = 1,976 test operation pairs).
- **Downstream Learners**: GBDT (`XGBoost`) and `TabICLv2`.

## 3. Real-Error Cell-Level Benchmark (5 Tables)
- Official **Raha / Baran** benchmark tables (`Hospital`, `Flights`, `Beers`, `Rayyan`, `Movies`) with human-curated clean ground truth, used strictly for **zero-shot** evaluation of cell-level $p_{\text{fix}}$ AUROC and $n_{\text{harm}}$ ranking.
