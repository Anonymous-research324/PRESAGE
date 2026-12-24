# Reproducing PRESAGE Experiments

- **Paper**: *PRESAGE: Forecasting the Effects of Tabular Data Cleaning for Classification* (PVLDB, Vol. 20, No. 1, 2027)
- **Frozen Protocol SHA-256**: `be30f4ca6426d918505ea640c9797de9afc929fed07666895b4fdd23e18dbbb7` (`protocol/confirmed_experiment_protocol.json`)
- **Locked Split SHA-256**: `d6e52f3cf3e4aa83d424b7529b1beb9a99ecf6c256219929e582e7d01d1ce272` (`protocol/t5_split_manifest.json`)
- **Fixed Random Seeds**: `[42, 1024, 2025, 3407, 7777]`

## 1. Environment & Unit Tests

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -v src/tests/test_ops.py src/tests/test_decide.py
```

All 31 unit tests cover reversible candidate edit operators (`O1–O9`) and conformal calibration/screening logic.

## 2. Repository Layout for Reproduction

Scripts expect external datasets and trained checkpoints under standard local directories:

- `data/` — OpenML-CC18 tables (`data/openml_cc18/`), UCI OULAD archive (`data/oulad/`), Raha/Baran natural-error tables (`data/real_errors/`), and generated synthetic/processed caches (`data/synthetic/`, `data/processed/`). Raw benchmark datasets are publicly downloadable from their original sources (see `DATASET_CARD.md`).
- `checkpoints/wm_v4_stageB4/` — Trained 5-seed `wm_v4_96k_seed{42,1024,2025,3407,7777}.pt` model checkpoints (omitted from the git tree to keep the repository lightweight; reproduce via Step 3 below).
- `results/statistics/` — Precomputed 5-seed JSON result logs backing every table and figure in the paper (included directly in this repository).

## 3. Training from Scratch

```bash
# Paired synthetic pretraining (96k edits from 8k SCMs, O5/O7 held out)
PYTHONPATH=src python experiments/synthetic/build_and_train_wm_v4.py
```

Note: `experiments/synthetic/build_and_train_wm_v3.py` and `experiments/real_world/eval_wm_v3_real_world.py` are retained because final evaluation scripts import shared helper utilities (`GLOBAL_STAT_DIM`, `extract_global_diff_stats`, `within_table_ranking_loss`, `_load_real_bundle`) and because the 24k paired precursor is compared in Figure 2a.

## 4. Benchmark Preparation & Evaluation

1. **Real-World Benchmark Preparation** (29 OpenML-CC18 + OULAD):
   - `src/prior/prepare_oulad_real.py`
   - `src/prior/build_t5_benchmark.py`
2. **Main Real-World Evaluation (`PRESAGE` & `PRESAGE+`)**:
   - `experiments/real_world/eval_wm_v4_real_world.py`
   - `experiments/real_world/run_wm_v4_plus_h1_h2_target.py`
3. **VLDB Evaluation, Timing, Fallback Sensitivity & Revision Diagnostics**:
   - `experiments/real_world/run_vldb_unified_eval.py`
   - `experiments/real_world/run_vldb_aligned_timing.py`
   - `experiments/real_world/run_vldb_fallback_sensitivity.py`
   - `experiments/real_world/run_vldb_supplementary_eval.py`
   - `experiments/vldb_revision/{predict,refit,aggregate_refits,stats,figures_v38,o8_timing,case17_timing}.py`
4. **Zero-Shot Natural-Error Cell Transfer (Raha / Baran)**:
   - `experiments/real_world/eval_5_real_error_tables.py`
5. **Baselines & Boundary Diagnostics**:
   - `experiments/real_world/run_t6_real_llm_simulator.py` (`Qwen2.5-3B-Instruct`)
   - `experiments/real_world/run_t6_comet_baseline.py` (Importance and Dirtiness)
   - `experiments/real_world/run_t4_tabiclv2_backbone_ft.py` (TabICLv2 Embedding Ranker)
   - `experiments/synthetic/run_t9_1_causal_graph_bias.py`
   - `experiments/real_world/run_t9_2_online_feedback.py`
   - `experiments/real_world/run_t9_4_beam_search.py`
