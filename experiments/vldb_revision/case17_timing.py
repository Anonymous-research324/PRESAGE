"""Measure O8-free dirty validation costs on the locked candidate pool."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.model_selection import train_test_split
import torch

root = Path.cwd()
sys.path.insert(0, str(root/'experiments/real_world'))
sys.path.insert(0, str(root/'experiments/vldb_revision'))
from refit import fixed_cases, make_tables, dirty_table, edited_data, MODEL_SEEDS, T5_ERROR_CONFIGS, _eval_gbdt_multiclass
from run_tabiclv2_downstream import _eval_tabicl
from tabicl import TabICLClassifier

parser=argparse.ArgumentParser()
parser.add_argument('--shard',type=int,required=True)
parser.add_argument("--case",type=int,required=True)
args=parser.parse_args()
rows, cases=fixed_cases()
split_names=['cfg1_missing_outlier','cfg2_mar_format_dup','cfg3_mnar_label']
pred_dir=root/'experiments/vldb_revision'
out=root/'results/v42_o8_timing'
meta=json.loads((root/'data/processed/t5_test_benchmark_LOCKED.json').read_text())
tabular=TabICLClassifier(device='cuda',n_estimators=2,random_state=42)

def cache(learner):
    result=defaultdict(list)
    for seed in MODEL_SEEDS:
        with np.load(pred_dir/f'pred_{learner}_o8free_{seed}.npz') as p:
            for tid in np.unique(p['tid']):
                ids=np.flatnonzero(p['tid']==tid)
                safe=ids[p['lo'][ids]>=float(p['cutoff'])]
                picked=safe[np.argsort(-p['med'][safe])[:5]]
                orig=p['orig']
                r=rows[int(orig[ids[0]])]
                result[r['table_name'],r['error_config']].append((seed,orig[ids].tolist(),orig[picked].tolist()))
    return result

pred={learner:cache(learner) for learner in ('gbdt','tabiclv2')}

def timer(learner,dtr,dva,target,split_seed):
    start=perf_counter()
    if learner=='gbdt':
        try:
            result=_eval_gbdt_multiclass(dtr,dva,target,seed=split_seed)
        except ValueError as err:
            if 'Invalid classes inferred' not in str(err) and 'only one class' not in str(err).lower():
                raise
            result={'roc_auc':.5}
    else:
        result=_eval_tabicl(dtr,dva,target,seed=split_seed,clf=tabular)
        torch.cuda.synchronize()
    return (perf_counter()-start)*1000, result

def run_case(entry,config_index):
    name=entry['table_name']
    key=name,split_names[config_index]
    target=entry['target_col']
    clean,_,schema=make_tables(entry)
    dirty=dirty_table(clean,schema,name,T5_ERROR_CONFIGS[config_index],config_index)
    split_seed=42+config_index*13
    try:
        dtr,dva=train_test_split(dirty,test_size=.25,random_state=split_seed,stratify=dirty[target])
    except ValueError:
        dtr,dva=train_test_split(dirty,test_size=.25,random_state=split_seed)
    dtr,dva=dtr.reset_index(drop=True),dva.reset_index(drop=True)
    candidates={i:rec for i,rec in cases[key] if not rec['op_name'].startswith('O8')}
    previews={}
    fitted={}
    for learner in pred:
        _,_=timer(learner,dtr,dva,target,split_seed)
    bases={learner:timer(learner,dtr,dva,target,split_seed)[0] for learner in pred}
    for i,rec in candidates.items():
        started=perf_counter()
        preview=edited_data(dirty,rec,clean)
        previews[i]=(perf_counter()-started)*1000
        started=perf_counter()
        newtrain=edited_data(dtr,rec,clean)
        reapply=(perf_counter()-started)*1000
        fitted[i]={learner:reapply+timer(learner,newtrain,dva,target,split_seed)[0] for learner in pred}
    measures={}
    for learner,selection in pred.items():
        details=[]
        for seed,available,selection_ids in selection[key]:
            assert set(selection_ids)<=set(available)<=set(candidates)
            def verify(indices):
                return bases[learner]+sum(fitted[i][learner] for i in indices)
            rng=np.random.default_rng(seed+config_index)
            heuristic=sorted(available,key=lambda i:(candidates[i]['n_rows_deleted'],candidates[i]['n_cells_modified'],i))[:5]
            random=np.mean([verify(rng.choice(available,min(len(available),5),replace=False)) for _ in range(100)])
            details.append({'seed':seed,'presage_verification_ms':verify(selection_ids),
                'presage_checks':len(selection_ids),'heuristic_verification_ms':verify(heuristic),
                'random_verification_ms':float(random),'exhaustive_verification_ms':verify(available),
                'no_op_ms':0.0,'preview_ms':sum(previews[i] for i in available)})
        measures[learner]=details
    return {'table_name':name,'config_idx':config_index,'measures':measures}

for index, entry in enumerate(meta):
    if index!=17:
        continue
    for cfg in [args.case]:
        dst=out/f'{index:02d}_{cfg}.json'
        if dst.exists():
            continue
        value=run_case(entry,cfg)
        tmp=dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(value,indent=2))
        tmp.replace(dst)
        print(index,cfg,entry['table_name'],flush=True)
