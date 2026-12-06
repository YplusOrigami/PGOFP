#!/usr/bin/env python3
"""Distill a qualified fixed-state FM teacher into a one-NFE conditional student."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from rlharness.experiments.kappa_distillation import distill


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('teacher',type=Path)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/validation/kappa_transport/distilled'))
    parser.add_argument('--steps',type=int,default=20000)
    parser.add_argument('--initial-checkpoint',type=Path)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--test-seed-base',type=int,default=700000)
    parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--require-fit',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1)
    report=distill(args.teacher,args.output_dir,steps=args.steps,seed=args.seed,initial_checkpoint=args.initial_checkpoint,lr=args.lr,test_seed_base=args.test_seed_base)
    print('fit_passed',report['fit_passed'])
    return 1 if args.require_fit and not report['fit_passed'] else 0


if __name__=='__main__':raise SystemExit(main())
