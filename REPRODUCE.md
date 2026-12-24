# Reproducing PRESAGE Experiments

- **Paper**: *PRESAGE: Pre-Execution Consequence Simulation for Safe Tabular Data Operations*
- **Frozen Protocol SHA-256**: `be30f4ca6426d918505ea640c9797de9afc929fed07666895b4fdd23e18dbbb7` (`protocol/confirmed_experiment_protocol.json`)
- **Locked Split SHA-256**: `d6e52f3cf3e4aa83d424b7529b1beb9a99ecf6c256219929e582e7d01d1ce272` (`protocol/t5_split_manifest.json`)
- **Fixed Random Seeds**: `[42, 1024, 2025, 3407, 7777]`

## 1. Environment & Unit Tests

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -v src/tests/test_ops.py src/tests/test_decide.py
```

## 2. Pretrained Neural Network Checkpoints

All 5-seed pretrained **PRESAGE (`wm_v4`)** checkpoints are included directly in `checkpoints/wm_v4/`:
- `wm_v4_96k_seed42.pt`
- `wm_v4_96k_seed1024.pt`
- `wm_v4_96k_seed2025.pt`
- `wm_v4_96k_seed3407.pt`
- `wm_v4_96k_seed7777.pt`

To re-train from scratch on the 96k synthetic prior:
```bash
PYTHONPATH=src python experiments/synthetic/build_and_train_wm_v4.py
```

## 3. Real-World Evaluation, Baselines & Extended Studies

1. **Real-World Benchmark Preparation** (OpenML-CC18 + UCI OULAD ID 349):
   - `src/prior/prepare_oulad_real.py`
   - `src/prior/build_t5_benchmark.py`
2. **Main Real-World Evaluation (`wm_v4` & `wm_v4+`)**:
   - `experiments/real_world/eval_wm_v4_real_world.py`
   - `experiments/real_world/run_wm_v4_plus_h1_h2_target.py`
3. **Zero-Shot 5 Real-Error Tables (Raha / Baran)**:
   - `experiments/real_world/eval_5_real_error_tables.py`
4. **Baselines & Scale Point**:
   - `experiments/real_world/run_t6_real_llm_simulator.py` (`Qwen2.5-3B-Instruct`)
   - `experiments/real_world/run_t6_comet_baseline.py` (COMET-inspired)
   - `experiments/real_world/run_t4_tabiclv2_backbone_ft.py` (TabICLv2 pretrained backbone FT)
5. **Extended Studies (T9)**:
   - `experiments/synthetic/run_t9_1_causal_graph_bias.py` (Partial Causal Graph Bias)
   - `experiments/real_world/run_t9_2_online_feedback.py` (In-Context Online Feedback)
   - `experiments/real_world/run_t9_4_beam_search.py` (Multi-Step Beam Search vs. Greedy)
6. **Re-generating Paper Figures**:
   - `experiments/real_world/plot_all_experiments.py`
   - `experiments/real_world/plot_framework_diagram.py`
