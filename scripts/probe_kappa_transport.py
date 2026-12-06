#!/usr/bin/env python3
"""Scalar analytic diagnostic: independent vs within-condition OT pairing, unchanged teacher marginals."""
import argparse
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from rlharness.experiments.kappa_recipes import trial


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['screen','batch','confirm','teacher','all'],default='screen')
    parser.add_argument('--confirm-steps',type=int,default=20000)
    parser.add_argument('--steps',type=int,default=10000)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/validation/kappa_transport'))
    parser.add_argument('--method',choices=['all','flow_matching','meanflow'],default='all')
    args=parser.parse_args(); torch.set_num_threads(1)
    rows=[]
    if args.phase in ('screen','all') and args.method in ('all','flow_matching'):
        for coupling,sampler in itertools.product(['independent','scalar_ot'],['uniform','endpoint_mixture']):
            name=f'fm_{coupling}_{sampler}'
            result=trial(args.output_dir/name,recipe={'fm_time_sampling':sampler},method='flow_matching',coupling=coupling,steps=args.steps)
            rows.append({'name':name,'report':str(args.output_dir/name/'summary.json'),
                         'validation':result['validation'],'test':result['test']})
    if args.phase in ('screen','all') and args.method in ('all','meanflow'):
        for power in [0.0,1.0]:
            name=f'mf_ot_p{power:g}'
            result=trial(args.output_dir/name,recipe={'loss_power':power},coupling='scalar_ot',steps=args.steps)
            rows.append({'name':name,'report':str(args.output_dir/name/'summary.json'),
                         'validation':result['validation'],'test':result['test']})
    if rows:
        (args.output_dir/f'{args.method}_results.json').write_text(json.dumps(rows,indent=2))
    if args.phase in ('batch','all'):
        for coupling in ['scalar_ot','independent']:
            trial(args.output_dir/f'mf_{coupling}_pairs1280',recipe={'loss_power':1.0},coupling=coupling,pairs=1280,steps=args.steps)
    if args.phase in ('confirm','all'):
        rows=[]
        for seed in [17,29,43]:
            r=trial(args.output_dir/'confirm'/f'ot_s{seed}',recipe={'loss_power':1.0,'time_sampling':'uniform','diagonal_ratio':.5},
                    coupling='scalar_ot',seed=seed,steps=args.confirm_steps)
            rows.append({'seed':seed,'validation':r['validation'],'test':r['test']})
            (args.output_dir/'confirm.json').write_text(json.dumps(rows,indent=2))
    if args.phase in ('teacher','all'):
        trial(args.output_dir/'fm_ot_endpoint_pairs1280',recipe={'fm_time_sampling':'endpoint_mixture','ode_steps':64},
              method='flow_matching',coupling='scalar_ot',pairs=1280,steps=args.confirm_steps,check_every=5000)


if __name__=='__main__':main()
