from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import importlib.metadata
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from prior.build_t5_benchmark import (
    T5_ERROR_CONFIGS, apply_operation, inject_errors, deterministic_table_seed, _eval_gbdt_multiclass,
)

OUT = ROOT / "experiments/vldb_revision"
DATA = ROOT / "data/processed"
MODEL_SEEDS = [42, 1024, 2025, 3407, 7777]
SPLITS = [42, 1024, 2025, 3407, 7777]


def make_tables(entry):
    name, label = entry["table_name"], entry["target_col"]
    path = ROOT / ("data/oulad/oulad_student_table.csv" if name == "oulad_student" else f"data/openml_cc18/{name}.csv")
    frame = pd.read_csv(path).dropna(subset=[label]).reset_index(drop=True)
    if len(frame) > 5000:
        frame, _ = train_test_split(frame, train_size=5000, random_state=42, stratify=frame[label])
        frame = frame.reset_index(drop=True)
    train, test = train_test_split(frame, test_size=0.2, random_state=42, stratify=frame[label])
    types = {c: "target" if c == label else "num" if pd.api.types.is_numeric_dtype(frame[c]) else "cat" for c in frame}
    meta = {"col_types": types, "fd_pair": None, "target_col": label}
    return train.reset_index(drop=True), test.reset_index(drop=True), meta


def dirty_table(clean, meta, name, config, idx):
    rng = np.random.default_rng(42 + idx * 97 + deterministic_table_seed(name))
    dirty = clean.copy(deep=True)
    for error, rate in config["errors"]:
        dirty, _ = inject_errors(dirty, meta, error, rng, rate=rate)
    return dirty


def edited_data(dirty, rec, clean):
    gt = clean if rec["op_name"].startswith("O8") else None
    return apply_operation(dirty, rec["op_name"], params=rec["params"], ground_truth=gt).df_new


def utility(frame, target, label, seed, failures):
    try:
        return _eval_gbdt_multiclass(frame, target, label, seed)["roc_auc"]
    except ValueError as err:
        if not ("Invalid classes inferred" in str(err) or "only one class" in str(err).lower()):
            raise
        failures.append(str(err))
        return 0.5


def fixed_cases():
    rows = json.loads((DATA / "t5_smart_test_cache.recs.json").read_text())
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["table_name"], row["error_config"]].append((i, row))
    return rows, groups


def shortlist_map(rows):
    by_case = defaultdict(dict)
    for seed in MODEL_SEEDS:
        with np.load(OUT / f"pred_gbdt_o8free_{seed}.npz") as pred:
            for tid in np.unique(pred["tid"]):
                ids = np.flatnonzero(pred["tid"] == tid)
                safe = ids[pred["lo"][ids] >= float(pred["cutoff"])]
                picked = safe[np.argsort(-pred["med"][safe])[:5]]
                r0 = rows[int(pred["orig"][ids[0]])]
                by_case[r0["table_name"], r0["error_config"]][seed] = [int(i) for i in pred["orig"][picked]]
    return by_case


def cross_metrics(dirty, clean, test, label, records, cfg_idx):
    failures = []
    seeds = [s + cfg_idx * 13 for s in MODEL_SEEDS]
    base = [utility(dirty, test, label, s, failures) for s in seeds]
    results = {}
    for i, record in records:
        edited = edited_data(dirty, record, clean)
        results[i] = [utility(edited, test, label, s, failures) - b for s, b in zip(seeds, base)]
    archived = [abs(float(row["delta_u_auc"]) - results[i][0]) for i, row in records]
    return {"values": results, "base": base, "original_abs_difference": archived, "n_degenerate_exceptions": len(failures)}


def split_frames(dirty, label, split_seed, group_hash, grouped):
    if grouped:
        train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=split_seed).split(dirty, groups=group_hash))
        assert not set(group_hash[train_idx]) & set(group_hash[val_idx])
        train, val = dirty.iloc[train_idx], dirty.iloc[val_idx]
    else:
        try:
            train, val = train_test_split(dirty, test_size=.25, random_state=split_seed, stratify=dirty[label])
        except ValueError:
            train, val = train_test_split(dirty, test_size=.25, random_state=split_seed)
    return train.reset_index(drop=True), val.reset_index(drop=True)


def verifier_scores(dirty, label, records, shortlists, cfg_idx):
    failures = []
    by_id = dict(records)
    ids = sorted({i for seq in shortlists.values() for i in seq if not by_id[i]["op_name"].startswith("O9")})
    groups = pd.util.hash_pandas_object(dirty, index=False).to_numpy()
    result = {}
    for mode, grouped in [("ordinary", False), ("grouped", True)]:
        runs = []
        for raw in SPLITS:
            train, val = split_frames(dirty, label, raw + cfg_idx * 13, groups, grouped)
            base = utility(train, val, label, 42 + cfg_idx * 13, failures)
            scores = {}
            for i in ids:
                edited = edited_data(train, by_id[i], None)
                scores[i] = utility(edited, val, label, 42 + cfg_idx * 13, failures) - base
            runs.append({"scores": scores, "validation_rows": len(val), "train_rows": len(train)})
        result[mode] = runs
    return {"runs": result, "shortlists": shortlists, "n_degenerate_exceptions": len(failures)}


def run(task):
    mode, entry = task
    name, label = entry["table_name"], entry["target_col"]
    path = OUT / mode / f"{name}.json"
    if path.is_file():
        return name
    rows, cache = fixed_cases()
    shortlists = shortlist_map(rows) if mode == "verifier" else None
    train, test, meta = make_tables(entry)
    output = {}
    start = time.monotonic()
    for idx, config in enumerate(T5_ERROR_CONFIGS):
        key = name, config["name"]
        dirty = dirty_table(train, meta, name, config, idx)
        if mode == "cross":
            result = cross_metrics(dirty, train, test, label, cache[key], idx)
        else:
            result = verifier_scores(dirty, label, cache[key], shortlists[key], idx)
        output[config["name"]] = result
        print(f"{mode} {name} {config['name']} complete", flush=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"table": name, "configs": output, "wall_seconds": time.monotonic() - start,
                                "xgboost_version": importlib.metadata.version("xgboost")}))
    temp.replace(path)
    return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cross", "verifier"])
    parser.add_argument("--table")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    (OUT / args.mode).mkdir(parents=True, exist_ok=True)
    entries = json.loads((DATA / "t5_test_benchmark_LOCKED.json").read_text())
    tasks = [(args.mode, r) for r in entries if args.table is None or args.table == r["table_name"]]
    assert tasks
    if args.table:
        run(tasks[0])
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            for name in pool.map(run, tasks):
                print(f"wrote {args.mode} {name}", flush=True)
