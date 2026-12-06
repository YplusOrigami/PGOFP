#!/usr/bin/env python3
"""Qualify a fixed-state FM checkpoint before one-step distillation, without test-based selection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from rlharness.algorithms.best_of_kappa import ConditionalFlow
from rlharness.experiments.kappa_recipes import EVAL_LEVELS,evaluate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--samples',type=int,default=16384)
    args=parser.parse_args()
    if args.samples<4096:parser.error('qualification requires >=4096 samples per level per seed')
    torch.set_num_threads(1)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if state['method']!='flow_matching':parser.error('requires an analytic FM checkpoint')
    actor=ConditionalFlow(1,1,hidden=state['hidden'],method='flow_matching',**state['recipe'])
    actor.load_state_dict(state['actor']);seed=state['seed'];grid=[]
    for steps in [64,128,256]:
        actor.ode_steps=steps
        grid.append({'ode_steps':steps,'validation':evaluate(actor,EVAL_LEVELS,4096,seed+100000)})
    smallest=min(x['validation']['worst_error'] for x in grid)
    selected=min((x for x in grid if x['validation']['worst_error']<=smallest+.001),key=lambda x:x['ode_steps'])
    actor.ode_steps=selected['ode_steps'];tests=[]
    for test_seed in [seed+400000,seed+500000,seed+600000]:
        result=evaluate(actor,EVAL_LEVELS,args.samples,test_seed)
        tests.append({'seed':test_seed,**result})
        print(test_seed,result['worst_error'],flush=True)
    q={'samples_per_level_per_seed':args.samples,'validation':selected['validation'],'validation_grid':grid,
       'test_batches':tests,'recipe':{**state['recipe'],'ode_steps':actor.ode_steps},'threshold':.05,
       'source_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
       'fit_passed':selected['validation']['fit_passed'] and all(t['fit_passed'] for t in tests)}
    out=args.checkpoint.parent
    (out/'robust_qualification.json').write_text(json.dumps(q,indent=2))
    if q['fit_passed']:torch.save({**state,'recipe':q['recipe'],'qualification':q},out/'qualified_teacher.pt')
    print('qualified',q['fit_passed'])
    return 0 if q['fit_passed'] else 1


if __name__=='__main__':raise SystemExit(main())
