from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np

base = Path(sys.argv[1])
seeds = [42, 1024, 2025, 3407, 7777]
cache = json.loads(Path(sys.argv[2]).read_text())
by_case = defaultdict(list)
for i,r in enumerate(cache):
    by_case[r["table_name"],r["error_config"]].append(i)
cross = {r["table"]:r["configs"] for f in (base/"cross").glob("*.json") if (r:=json.loads(f.read_text()))}
ver = {r["table"]:r["configs"] for f in (base/"verifier").glob("*.json") if (r:=json.loads(f.read_text()))}
assert set(cross)==set(ver)=={t for t,c in by_case}
assert len(by_case)==60


def point(values):
    src = np.array([np.mean(values[t]) for t in sorted(values)])*1e4
    indices = np.random.default_rng(2027).integers(0,len(src),(10000,len(src)))
    return {"mean":float(src.mean()),"ci":[float(x) for x in np.quantile(src[indices].mean(axis=1),[.025,.975])]}


def comp(a,b):
    return point({t:np.asarray(a[t])-b[t] for t in a})


def best(pool, scores):
    return max([None]+pool, key=lambda i: scores.get(i,0.))


def eval_choice(idx, axis):
    return axis[idx] if idx is not None else 0.


def hindsight(values, pool, fixed_proxy):
    y = np.array([values[i] for i in pool])
    if len(y):
        results = np.vstack([np.zeros(len(seeds)),y])
        chosen = results.argmax(axis=0)
        matrix = results[chosen,:]
        insample = matrix.diagonal()
        held_out = matrix[~np.eye(len(seeds),dtype=bool)]
    else:
        insample = held_out = np.zeros(len(seeds))
    return {"same":float(np.mean(insample)), "cross":float(np.mean(held_out)),
            "verifier":float(np.mean(values[fixed_proxy])) if fixed_proxy is not None else 0.}


by_pool = {k:{p:defaultdict(list) for p in ["same","cross","verifier"]} for k in ["full","o8free","fixed"]}
policy = defaultdict(lambda: defaultdict(list))
commit = defaultdict(list)
harm = defaultdict(list)
sd = []
arch_diff = []
exceptions = [0,0]
sizes = defaultdict(list)
for (table,config), ids in by_case.items():
    obs, check = cross[table][config], ver[table][config]
    values = {int(k): np.asarray(v) for k,v in obs["values"].items()}
    assert set(values) == set(ids)
    sd.extend(np.std(list(values.values()),axis=1))
    arch_diff.extend(obs["original_abs_difference"])
    exceptions[0] += obs["n_degenerate_exceptions"]
    exceptions[1] += check["n_degenerate_exceptions"]
    proxy = {i: cache[i]["delta_u_dirty_val_auc"] for i in ids}
    pools = {"full":[ids], "o8free":[[i for i in ids if not cache[i]["op_name"].startswith("O8")]],
             "fixed":[check["shortlists"][str(seed)] for seed in seeds]}
    for name, lists in pools.items():
        for pool in lists:
            for kind,v in hindsight(values,pool,best(pool,proxy)).items():
                by_pool[name][kind][table].append(v)
    measured = {mode:[{int(k):v for k,v in record["scores"].items()} for record in runs] for mode,runs in check["runs"].items()}
    for mode, runs in check["runs"].items():
        sizes[mode].extend([r["validation_rows"] for r in runs])
    for seed in seeds:
        pool = check["shortlists"][str(seed)]
        conditions = {"archived_dirty": [proxy]}
        for mode,scores in measured.items():
            conditions[f"{mode}_first"] = scores[:1]
            conditions[f"{mode}_individual"] = scores
            conditions[f"{mode}_aggregate"] = [{i: float(np.mean([s.get(i,0.) for s in scores])) for i in pool}]
        for name, scores in conditions.items():
            chosen = [best(pool,d) for d in scores]
            realized = [eval_choice(i,{j:cache[j]["delta_u_auc"] for j in pool}) for i in chosen]
            policy[name][table].append(float(np.mean(realized)))
            commit[name].extend(i is not None for i in chosen)
            harm[name].extend(v < -1e-6 for v in realized)

out = {"hindsight":{}, "verifier":{}, "max_original_abs_difference":float(np.max(arch_diff)),
       "median_original_abs_difference":float(np.median(arch_diff)), "candidate_learner_seed_median_sd_e4":float(np.median(sd)*1e4),
       "covered_source_tables":len(cross), "covered_configs":len(by_case),
       "recoverable_degenerate_exceptions":exceptions, "mean_validation_rows":{k:float(np.mean(v)) for k,v in sizes.items()}}
for name,row in by_pool.items():
    out["hindsight"][name] = {k:point(v) for k,v in row.items()}
    out["hindsight"][name]["same_minus_verifier"] = comp(row["same"],row["verifier"])
    out["hindsight"][name]["cross_minus_verifier"] = comp(row["cross"],row["verifier"])
    out["hindsight"][name]["same_minus_cross"] = comp(row["same"],row["cross"])
for name,values in policy.items():
    out["verifier"][name] = point(values)
    out["verifier"][name]["commit_fraction"] = float(np.mean(commit[name]))
    out["verifier"][name]["harm_fraction_among_commits"] = float(sum(harm[name])/sum(commit[name])) if sum(commit[name]) else 0.
for treatment,control in [("grouped_first","archived_dirty"),("grouped_first","ordinary_first"),
                          ("grouped_individual","ordinary_individual"),("grouped_aggregate","ordinary_aggregate"),
                          ("grouped_aggregate","grouped_first"),("ordinary_aggregate","ordinary_first")]:
    out["verifier"][treatment+"_vs_"+control] = comp(policy[treatment],policy[control])
(base/"refit_summary.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
