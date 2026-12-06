"""A failed / undersampled teacher cannot silently enter transport distillation."""
import pytest
import torch

from rlharness.experiments.kappa_distillation import load_qualified_teacher


@pytest.mark.parametrize('qualification',[
    {},
    {'fit_passed':False},
    {'fit_passed':True,'threshold':.05,'samples_per_level_per_seed':128,
     'validation':{'fit_passed':True},'test_batches':[{'worst_error':.01}]},
    {'fit_passed':True,'threshold':.05,'samples_per_level_per_seed':4096,
     'validation':{'fit_passed':True},'test_batches':[{'worst_error':.06}]},
])
def test_unqualified_teacher_is_rejected(tmp_path,qualification):
    path=tmp_path/'teacher.pt'
    torch.save({'method':'flow_matching','qualification':qualification},path)
    with pytest.raises(ValueError,match='teacher must pass'):
        load_qualified_teacher(path)
