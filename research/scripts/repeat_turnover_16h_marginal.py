"""Redistribute a fully predicted 16-hour fraction profile using a second model's ranks."""
import json
from pathlib import Path
import sys

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_npz,save_json


def match_distribution(score,reference):
    score=np.asarray(score);reference=np.asarray(reference)
    if score.ndim!=1 or not len(score) or score.shape!=reference.shape or not all(np.isfinite(v).all() for v in (score,reference)):
        raise ValueError('Two finite enrolled protein forecasts of equal length are required')
    order=np.argsort(score,kind='stable');ordered=score[order];marginal=np.sort(reference.astype(float))
    starts=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1];counts=np.diff(np.r_[starts,len(score)])
    levels=np.add.reduceat(marginal,starts)/counts
    predictions=np.empty(len(score));predictions[order]=np.repeat(levels,counts)
    return predictions


def issue(root,repo):
    field=root/'primary.npz';area=root/'rank_marginal';area.mkdir(exist_ok=True)
    original=json.loads((root/'issue_restore.json').read_text())
    with np.load(field) as b:ids,names,values=b['ids'],b['names'].tolist(),b['values']
    if len(ids)!=1024 or len(names)!=44 or names[0]!='nominee':raise ValueError('Different original forecast roster')
    reference=values[:,names.index('public/direct/tabicl/mean')]
    converted=np.column_stack([match_distribution(values[:,i],reference) for i in range(len(names))])
    labels=['matched/'+names[0],*names,*['matched/'+n for n in names[1:]]]
    out=area/'field.npz';save_npz(out,dict(ids=ids,names=np.array(labels),values=np.column_stack([converted[:,0],values,converted[:,1:]])))
    save_json(area/'issued.json',dict(original_issue=original['release'],original_field=digest(field),field=digest(out),
              rule=digest(Path(__file__)),protocol=digest(repo/'docs/repeat_turnover_16h_marginal_plan.md'),
              rows=len(ids),methods=len(labels),target_values_used_to_compute_forecasts=0,study_status='historical development'))


if __name__=='__main__':issue(Path(sys.argv[1]),Path(sys.argv[2]))
