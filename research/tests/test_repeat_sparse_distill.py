"""Privileged information may affect historical labels only."""
import numpy as np
import torch

from scripts.repeat_sparse_learning import EXTRA, PREDICT, SEEN
from scripts.repeat_sparse_distill import adapt, lesson, new_model, sparse
from scripts.repeat_surface_network import grid_cdf


def test_teacher_inputs_and_student_predictions():
    torch.manual_seed(72)
    old = new_model().eval()
    sample = torch.randint(0,20,(1,256,27)).float()
    inputs,y,teacher = lesson(old,sample)
    assert not teacher.requires_grad
    assert teacher.shape==y.shape==(1,128,6,64)
    torch.testing.assert_close(y,grid_cdf(sample[:,128:,PREDICT]))
    changed = sample.clone()
    changed[:,128:,PREDICT] = 100
    after = lesson(old,changed)
    torch.testing.assert_close(after[2],teacher)
    assert not torch.equal(y,after[1])
    changed[:,:,EXTRA] = 100
    inputs2,_,lesson2 = lesson(old,changed)
    for a,b in zip(inputs,inputs2):
        torch.testing.assert_close(a,b)
    assert not torch.equal(teacher,lesson2)
    result = sparse(old,sample[:,:128,SEEN+PREDICT],sample[:,128:,SEEN])
    torch.testing.assert_close(result,old(*inputs)[:,:,:6])
    assert result.diff().min()>=-1.e-6


def test_both_students_start_at_the_same_teacher_and_receive_distinct_updates():
    panels = {'Oxford-1':np.arange(256*27).reshape(256,27)%30}
    teacher = new_model().eval()
    start = teacher.project.weight.detach().clone()
    final = adapt(panels,teacher,'stable',steps=2,batch=1)
    torch.testing.assert_close(teacher.project.weight,start)
    assert set(final)=={'observed','distilled'}
    assert all(not torch.equal(p['project.weight'],start) for p in final.values())
    assert not torch.equal(final['distilled']['project.weight'],final['observed']['project.weight'])
