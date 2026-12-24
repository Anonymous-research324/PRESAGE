from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from scipy.stats import spearmanr, wilcoxon

root = Path.cwd()
proc = root / "data/processed"
res = root / "results/statistics/v38_revision"
files = root / "results/statistics"
scratch = Path(__file__).resolve().parents[2] / "results" / "scratch"
seeds = [42, 1024, 2025, 3407, 7777]
shards = [json.loads((scratch / "audit_shards" / f"seed_{seed}.json").read_text())["learners"] for seed in seeds]
meta = json.loads((proc / "t5_test_benchmark_LOCKED.json").read_text())
rows = json.loads((proc / "t5_smart_test_cache.recs.json").read_text())
cfgs = ["cfg1_missing_outlier", "cfg2_mar_format_dup", "cfg3_mnar_label"]
by_case = defaultdict(list)
for i, r in enumerate(rows):
    by_case[r["raw_table_idx"] * 10 + cfgs.index(r["error_config"])].append((i, r))
assert len(by_case) == 60
names = {r["raw_table_idx"]: r["table_name"] for r in rows}
widths = {e["table_name"]: e["n_cols"] - 1 for e in meta}
wide_sources = [i for i, name in names.items() if widths[name] > 24]
tab = {}
for path in (proc / "tabiclv2_shards").glob("test__*.json"):
    src = json.loads(path.read_text())
    tab[src["table_name"]] = src["records"]


def smooth_spearman(a, b):
    return 0. if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0 else float(spearmanr(a, b).statistic)


def vec(per_case):
    assert len(per_case) == 60
    return np.array([np.mean([per_case[10 * source + i] for i in range(3)]) for source in range(20)])


def audit_vector(learner, pool, item, key=None):
    def get(shard):
        arr = shard[learner][pool][item]
        arr = arr[key] if key else arr
        return vec({int(k):v for k,v in arr.items()})
    return np.mean([get(shard) for shard in shards], axis=0)


def inference(vec, scale=1.):
    a = vec * scale
    draws = np.random.default_rng(2027).integers(0, len(a), (10000, len(a)))
    low, high = np.quantile(a[draws].mean(axis=1), [.025,.975])
    p = float(wilcoxon(a).pvalue) if np.any(a != 0.) else 1.
    return {"mean": float(a.mean()), "ci": [float(low),float(high)], "p": p}


def holm(by_key):
    m = len(by_key)
    max_adj = 0.
    for rank, (key,val) in enumerate(sorted(by_key.items(), key=lambda item: item[1]["p"])):
        max_adj = max(max_adj, min(1., val["p"] * (m - rank)))
        by_key[key]["holm_p"] = max_adj


def cells(learner, rows):
    if learner == "gbdt":
        return [r for i,r in rows]
    return [tab[r["table_name"]][f"{r['error_config']}::{r['candidate_id']}"] for i,r in rows]


out = {}
out["pools"] = {}
out["wide"] = {names[i]: widths[names[i]] for i in wide_sources}
all_tests = defaultdict(dict)
for learner in ["gbdt", "tabiclv2"]:
    out["pools"][learner] = {}
    for pool, cap in [("full",33),("oracle_free",30)]:
        key = f"{learner}_{pool}"
        heuristic, hx, execs, harms, skipped = {}, {}, {}, {}, 0
        for cfg, rr in by_case.items():
            rr = [(i,r) for i,r in rr if pool == "full" or not r["op_name"].startswith("O8")]
            try:
                data = cells(learner, rr)
            except KeyError:
                discovered = [(i,r) for i,r in rr if f"{r['error_config']}::{r['candidate_id']}" in tab[r["table_name"]]]
                skipped += len(rr) - len(discovered)
                rr, data = discovered, cells(learner, discovered)
            edit_rank = sorted(range(len(rr)), key=lambda k: (rr[k][1]["n_rows_deleted"],rr[k][1]["n_cells_modified"],k))
            pairs = [(r["n_rows_deleted"],r["n_cells_modified"]) for _,r in rr]
            levels = {pair: -i for i, pair in enumerate(sorted(set(pairs)))}
            score = [levels[pair] for pair in pairs]
            y = [r["delta_u_auc"] for r in data]
            proxy = [r["delta_u_dirty_val_auc"] for r in data]
            heuristic[cfg] = smooth_spearman(score,y)
            # Tie-break by cache order for shortlist replay. The verifier abstains at nonpositive gain.
            eligible = edit_rank[:5]
            best = max(eligible, key=proxy.__getitem__)
            execs[cfg] = proxy[best] > 0.
            hx[cfg] = y[best] if execs[cfg] else 0.
            harms[cfg] = execs[cfg] and y[best] < -1e-6
        pool_out = out["pools"][learner][pool] = {
            "heuristic_rho": float(vec(heuristic).mean()),
            "heuristic_b5": inference(vec(hx), 1e4),
            "heuristic_b5_commits": int(sum(execs.values())),
            "heuristic_b5_harms": int(sum(harms.values())),
            "heuristic_rows_missing": skipped,
        }
        for method in ["plus","single","proxy"]:
            fld = f"spearman_{method}_per_cfg"
            raw = [np.mean(list(shard[learner][pool][fld].values())) for shard in shards]
            pool_out[f"{method}_rho"] = [float(np.mean(raw)),float(np.std(raw))]
            wide = [shard[learner][pool][fld][str(i*10+c)] for shard in shards for i in wide_sources for c in range(3)]
            pool_out[f"wide_{method}_rho"] = float(np.mean(wide))
        plus = audit_vector(learner,pool,"spearman_plus_per_cfg")
        proxy = audit_vector(learner,pool,"spearman_proxy_per_cfg")
        pool_out["plus_vs_proxy"] = inference(plus-proxy)
        pool_out["plus_vs_heuristic"] = inference(plus-vec(heuristic))
        for b in [1,2,3,5,10,cap]:
            replay = lambda who: audit_vector(learner,pool,"replay_plus",f"{who}_B{b}")
            cqr, median, random, raw = map(replay,["cqr", "med", "rand", "rawq"])
            single = audit_vector(learner,pool,"replay_single",f"cqr_B{b}")
            if b == 5:
                pool_out["heuristic_vs_plus_b5"] = inference(vec(hx)-cqr,1e4)
            for name, d in [("vs_random",cqr-random),("vs_median",cqr-median),("vs_raw",cqr-raw),
                            ("vs_noop",cqr),("single_vs_plus",single-cqr)]:
                all_tests[name][f"{key}_{b}"] = inference(d,1e4)

for test in all_tests.values():
    holm(test)
out["budget_tests"] = dict(all_tests)

stage3 = json.loads((files / "wm_v3_stageB3_complete_5seed.json").read_text())["per_seed"]
out["matched_prior"] = {}
for learner in ["gbdt","tabiclv2"]:
    stage_result = [r["learners"][learner]["val_10table_ft"] for r in stage3]
    out["matched_prior"][learner] = {}
    for method in ["wm", "diff"]:
        rho = [r[f"{method}_spearman_mean"] for r in stage_result]
        out["matched_prior"][learner][method] = [float(np.mean(rho)),float(np.std(rho))]
    for method in ["wm","diff"]:
        field = f"{method}_help_harm_acc"
        if field in stage_result[0]:
            out["matched_prior"][learner][f"{method}_acc"] = float(np.mean([r[field] for r in stage_result]))
(res / "ranking_budget_stats.json").write_text(json.dumps(out,indent=2))
