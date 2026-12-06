"""Analytic same-noise FM-to-one-step transport distillation, guarded by teacher qualification.

This is a separate objective from JVP MeanFlow; the student's inference is still one NFE.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..algorithms.best_of_kappa import ConditionalFlow
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_recipes import EVAL_LEVELS, evaluate


def load_qualified_teacher(path):
    state=torch.load(path,map_location='cpu',weights_only=False)
    q=state.get('qualification',{})
    batches=q.get('test_batches',[])
    if (state.get('method')!='flow_matching' or not q.get('fit_passed') or q.get('threshold',1)>.05 or
        q.get('samples_per_level_per_seed',0)<4096 or not q.get('validation',{}).get('fit_passed') or
        len(batches)<3 or len({b.get('seed') for b in batches})!=len(batches) or
        any(b.get('worst_error',1)>=.05 for b in batches)):
        raise ValueError('teacher must pass validation and independent qualification at the 0.05 line')
    teacher=ConditionalFlow(1,1,hidden=state['hidden'],method='flow_matching',**state['recipe'])
    teacher.load_state_dict(state['actor'])
    return freeze(teacher),state


def distill(path,out,*,steps=20000,pairs=320,cache_per_strength=16384,samples=16384,seed=11,check_every=2000,initial_checkpoint=None,lr=.001,test_seed_base=700000):
    teacher,state=load_qualified_teacher(path)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    levels=state['train_strengths']
    if pairs%len(levels) or min(steps,pairs,cache_per_strength)<1 or samples<4096:
        raise ValueError('invalid distillation budget or evaluation count')
    torch.manual_seed(seed)
    student=ConditionalFlow(1,1,hidden=state['hidden'],method='meanflow')
    if initial_checkpoint is not None:
        previous=torch.load(initial_checkpoint,map_location='cpu',weights_only=False)
        if previous.get('objective')!='teacher_transport':
            raise ValueError('warm-start checkpoint must use teacher_transport')
        student.load_state_dict(previous['actor'])
    ema=freeze(copy.deepcopy(student))
    optimizer=torch.optim.Adam(student.parameters(),lr=lr)
    g=torch.Generator().manual_seed(seed+7000)
    noises=torch.randn(cache_per_strength,1,generator=g)
    targets=[]
    for k in levels:
        actions=torch.cat([teacher.sample(torch.zeros(len(noises[i:i+512]),1),k,noise=noises[i:i+512])
                           for i in range(0,len(noises),512)])
        targets.append(torch.atanh(actions.clamp(-.999,.999)))
    targets=torch.stack(targets).detach()
    assert_finite('distillation cache',targets)
    indices_rng=torch.Generator().manual_seed(seed+8000)
    ki=torch.arange(len(levels)).repeat(pairs//len(levels))
    strengths=torch.tensor(levels).repeat(pairs//len(levels))
    obs=torch.zeros(pairs,1)
    best=float('inf'); history=[]; start=time.perf_counter()
    for step in range(1,steps+1):
        index=torch.randint(cache_per_strength,(pairs,),generator=indices_rng)
        noise=noises[index]
        endpoint=targets[ki,index]
        prediction=student.net.one_step(noise,student.condition(obs,strengths))
        loss=(prediction-endpoint).square().mean()
        assert_finite('teacher-transport loss',loss)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(student.parameters(),10)
        assert_finite('teacher-transport gradient',grad)
        for group in optimizer.param_groups:group['lr']=lr*(.1+.9*(1-(step-1)/steps))
        optimizer.step();ema_update(ema,student,.001)
        if step%check_every==0 or step==steps:
            row={'step':step,'loss':float(loss.detach())}
            for variant,model in [('raw',student),('ema',ema)]:
                validation=evaluate(model,EVAL_LEVELS,samples,seed+100000)
                row[variant]=validation['worst_error']
                if validation['worst_error']<best:
                    best=validation['worst_error']
                    torch.save({'actor':model.state_dict(),'hidden':state['hidden'],'method':'meanflow',
                                'objective':'teacher_transport','step':step,'variant':variant,'validation':validation},out/'best.pt')
            history.append(row)
            print(f"distill: {step}/{steps}, val={row['raw']:.4f}/{row['ema']:.4f}",flush=True)
    selected=torch.load(out/'best.pt',weights_only=False);student.load_state_dict(selected['actor'])
    batches=[]
    for test_seed in [seed+test_seed_base,seed+test_seed_base+100000,seed+test_seed_base+200000]:
        batches.append({'seed':test_seed,**evaluate(student,EVAL_LEVELS,samples,test_seed)})
    latency={}
    for name,model in [('teacher',teacher),('student',student)]:
        times=[]
        for _ in range(120):
            t=time.perf_counter();model.sample(torch.zeros(1,1),2);times.append((time.perf_counter()-t)*1000)
        latency[name]={'nfe':model.nfe,'p50_ms':float(np.median(times[20:])),
                       'p95_ms':float(np.quantile(times[20:],.95)),'critic_calls':0}
    report={'objective':'teacher_transport','teacher':str(path),'teacher_qualification':state['qualification'],
            'steps':steps,'lr':lr,'initial_checkpoint':str(initial_checkpoint) if initial_checkpoint else None,
            'test_seed_base':test_seed_base,'pairs_per_step':pairs,'cache_per_strength':cache_per_strength,
            'samples_per_level_per_seed':samples,'train_strengths':levels,'eval_strengths':EVAL_LEVELS,
            'best_step':selected['step'],'best_variant':selected['variant'],'validation':selected['validation'],
            'test_batches':batches,'fit_passed':selected['validation']['fit_passed'] and all(b['fit_passed'] for b in batches),
            'latency':latency,'history':history,'training_seconds':time.perf_counter()-start,
            'note':'Fixed analytic state. Not the JVP MeanFlow objective and not an RL convergence claim.'}
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    return report
