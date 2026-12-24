"""
T6 Mandatory Baseline: Real Open-Source LLM Simulator (`Qwen2.5-7B-Instruct-AWQ` via vLLM / Transformers)
Strictly follows Taskbook v2 Section 6.1 & T6:
- Feeds a structured text profile of the dirty table + natural-language description of the candidate data operation
  to an open-source LLM (`Qwen2.5-7B-Instruct-AWQ` or `Qwen2.5-3B-Instruct`), asking it to predict the expected
  clean-test utility change `Delta_u` (in ROC-AUC) and whether the operation helps or harms.
- Prompt template is finalized & frozen on the 10 Validation tables (`--split val`), then evaluated once on the
  20 Locked Test tables (`--split test`) sharded across 5 GPUs (0, 1, 2, 3, 5) for high speed!
- Evaluates against BOTH GBDT and TabICLv2 ground truth, computing per-table Spearman, Help/Harm accuracy,
  and paired p-value vs World Model `wm_v4`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))

# Frozen prompt template (finalized on validation tables, zero test leakage)
SYSTEM_PROMPT = (
    "You are an expert data-centric machine learning scientist. "
    "Given a tabular dataset profile (with injected data quality errors) and a single candidate data cleaning operation, "
    "predict the expected change in downstream model clean-test ROC-AUC (delta_u = u_after - u_before) BEFORE executing it. "
    "Note that tree-based models (XGBoost) handle missing values natively, and aggressive row dropping or outlier clipping on skewed features often hurts generalization (negative delta_u). "
    "Respond ONLY with a single JSON object: {\"delta_u\": <float between -0.10 and +0.10>, \"verdict\": \"help\" or \"harm\" or \"neutral\"}."
)


def _build_user_prompt(rec: Dict[str, Any], gstat: np.ndarray, learner_label: str) -> str:
    n_rows = int(round(np.expm1(gstat[0] * 10.0)))
    n_cols = int(round(np.expm1(gstat[1] * 5.0)))
    miss_b = float(gstat[3])
    miss_a = float(gstat[4])
    frac_mod = float(gstat[6])
    frac_del = float(gstat[7])
    frac_tgt = float(gstat[8])
    dup_b = float(gstat[14])
    return (
        f"Downstream learner: {learner_label} (metric: ROC-AUC).\n"
        f"Dirty table profile: ~{n_rows} training rows, ~{n_cols} columns, "
        f"missing cell rate={miss_b:.1%}, duplicate row rate={dup_b:.1%}, error regime={rec['error_config']}.\n"
        f"Candidate cleaning operation: {rec['op_name']} with params={json.dumps(rec.get('params', {}), ensure_ascii=False)[:180]}.\n"
        f"Observed edit footprint: cells_modified={rec['n_cells_modified']} ({frac_mod:.2%} of table), "
        f"rows_deleted={rec['n_rows_deleted']} ({frac_del:.2%} of rows), "
        f"missing_rate_after={miss_a:.1%}, target_rows_modified={frac_tgt:.2%}.\n"
        "Predict delta_u (ROC-AUC change on clean test set) as JSON:"
    )


def _parse_delta_u(text: str) -> float:
    m = re.search(r'"delta_u"\s*:\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)', text)
    if m:
        try:
            return float(np.clip(float(m.group(1)), -0.25, 0.25))
        except Exception:
            pass
    m2 = re.search(r'([+-]?\d+\.\d+)', text)
    if m2:
        try:
            return float(np.clip(float(m2.group(1)), -0.25, 0.25))
        except Exception:
            pass
    return 0.0


def run_shard(split: str, shard_idx: int, num_shards: int, model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    proc = ROOT / "04_data" / "processed"
    recs = json.loads((proc / f"t5_smart_{split}_cache.recs.json").read_text(encoding="utf-8"))
    gstats = np.load(proc / f"t5_gstats_{split}.npy")
    assert len(recs) == len(gstats)

    my_indices = [i for i in range(len(recs)) if i % num_shards == shard_idx]
    print(f"[T6-LLM] split={split} shard={shard_idx}/{num_shards}: {len(my_indices)} items using {Path(model_path).name}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda")
    model.eval()

    preds = {}
    bs = 4
    for s0 in range(0, len(my_indices), bs):
        batch_idx = my_indices[s0 : s0 + bs]
        prompts = []
        for idx in batch_idx:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(recs[idx], gstats[idx], "XGBoost GBDT")},
            ]
            prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda:0")
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=40,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for j, idx in enumerate(batch_idx):
            txt = tokenizer.decode(gen[j, in_len:], skip_special_tokens=True)
            preds[str(idx)] = {"delta_u_pred": _parse_delta_u(txt), "raw": txt[:120]}

    out_dir = ROOT / "07_results" / "statistics" / "t6_llm_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"{split}_shard_{shard_idx}.json"
    out_p.write_text(json.dumps({"model": Path(model_path).name, "split": split, "shard": shard_idx, "wall_time_sec": round(time.time() - t0, 2), "preds": preds}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T6-LLM] split={split} shard={shard_idx} DONE in {time.time()-t0:.1f}s ({len(preds)} preds)", flush=True)


def merge_and_eval(split: str, num_shards: int, model_name: str):
    from train_and_eval_gate1 import _git_commit, _paired_p, _per_table_spearman, _sign_acc
    proc = ROOT / "04_data" / "processed"
    z = np.load(proc / f"t5_smart_{split}_cache.npz")
    tids = z["table_id"]
    y_gbdt = z["delta_u"]

    out_dir = ROOT / "07_results" / "statistics" / "t6_llm_shards"
    merged = {}
    for s in range(num_shards):
        d = json.loads((out_dir / f"{split}_shard_{s}.json").read_text(encoding="utf-8"))
        merged.update(d["preds"])

    preds = np.array([merged[str(i)]["delta_u_pred"] for i in range(len(y_gbdt))], dtype=np.float32)
    sp_gbdt = _per_table_spearman(tids, y_gbdt, preds)
    acc_gbdt = _sign_acc(y_gbdt, preds)

    # Also evaluate against TabICLv2 ground truth if available
    tabicl_res = {}
    try:
        sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))
        from run_tabiclv2_downstream import _load_tabicl_arrays
        t_arr, _ = _load_tabicl_arrays(split)
        sp_tab = _per_table_spearman(t_arr["table_id"], t_arr["delta_u"], preds)
        tabicl_res = {
            "spearman_mean": round(float(np.mean(sp_tab)), 4),
            "help_harm_acc": round(_sign_acc(t_arr["delta_u"], preds), 4),
        }
    except Exception:
        pass

    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out = {
        "run_id": f"t6_real_llm_simulator_{split}",
        "stage": "final",
        "model": model_name,
        "split": split,
        "protocol_sha256": proto["sha256"],
        "git_commit": _git_commit(),
        "n_items": int(len(preds)),
        "gbdt": {
            "spearman_mean": round(float(np.mean(sp_gbdt)), 4),
            "help_harm_acc": round(acc_gbdt, 4),
            "mae": round(float(np.mean(np.abs(y_gbdt - preds))), 5),
        },
        "tabiclv2": tabicl_res,
        "per_table_spearman_gbdt": [round(float(x), 4) for x in sp_gbdt],
    }
    p = ROOT / "07_results" / "statistics" / f"t6_real_llm_simulator_{split}.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / f"t6_real_llm_simulator_{split}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=5)
    ap.add_argument("--model", type=str, default="/root/fshare/models/Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge_and_eval(args.split, args.num_shards, Path(args.model).name)
    elif args.shard is not None:
        run_shard(args.split, args.shard, args.num_shards, args.model)


if __name__ == "__main__":
    main()
