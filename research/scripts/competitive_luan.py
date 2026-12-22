"""Score the exact published Luan H1 profiles against the original TEST100 means."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from competitive_arc_reference_pds import Profiles, published
from competitive_crispri import dump

SUPPLEMENT = '8d3a5fc2b15fde7bd5946e1f3ea501b287c9cecdf924c6eb53709fb60e45e706'
PREDICTION = 'cea4874ec557b56622d66e5a414ebe8ecb59fee078e5f613a3316cbc9fffb4df'
SIX = ['unit_six_unit_gain','unit_six_selected_gain','liu_six_calibrated_unit_gain','liu_six_calibrated_selected_gain']


def index(source, requested):
    lookup = {name:i for i,name in enumerate(source)}
    if len(lookup) != len(source) or len(set(requested)) != len(requested) or not set(requested) <= set(lookup):
        raise ValueError('Non-unique or unavailable gene or perturbation')
    return [lookup[name] for name in requested]


def downstream_correlation(truth, prediction, targets, genes):
    columns = {g:i for i,g in enumerate(genes)}
    scores = []
    for name, observed, predicted in zip(targets, truth, prediction):
        mask = np.arange(len(genes)) != columns.get(name,-1)
        y=observed[mask]-observed[mask].mean()
        x=predicted[mask]-predicted[mask].mean()
        scale=np.linalg.norm(x)*np.linalg.norm(y)
        scores.append(float(x@y/scale) if scale else 0.)
    return np.asarray(scores)


def assay(path, targets, genes):
    with np.load(path,allow_pickle=False) as f:
        rows=index(f['groups'],['non-targeting',*targets])
        cols=index(f['genes'],genes)
        counts=f['n'][rows]
        values=f['mean'][np.ix_(rows,cols)]
        return values[0],values[1:],counts,float(f['median'])


def score(raw):
    supplement=(raw/'760514_file02.zip').read_bytes()
    if sha256(supplement).hexdigest()!=SUPPLEMENT:
        raise ValueError('Unexpected Luan supplement release')
    with ZipFile(BytesIO(supplement)) as archive:
        prediction=archive.read('reproducibility_v5/outputs/predictions_v5.npz')
    if sha256(prediction).hexdigest()!=PREDICTION:
        raise ValueError('Published prediction hash mismatch')
    with np.load(BytesIO(prediction),allow_pickle=False) as bank:
        targets=sorted(bank['targets'].tolist())
        genes=bank['genes'].tolist()
        luan=bank['predicted_means'][index(bank['targets'],targets)].astype(float)
    if luan.shape!=(100,18080) or np.min(luan)<0:
        raise ValueError('Unexpected released expression profiles')
    pred_ntc,_,train_n,train_median=assay(raw/'official_train_means.npz',[],genes)
    true_ntc,measured,test_n,test_median=assay(raw/'official_test_means.npz',targets,genes)
    if (train_n[0],test_n[0],test_n[1:].sum(),train_median,test_median)!=(38176,38176,132670,53912.,54125.5):
        raise ValueError('Official non-targeting groups or normalization changed')
    truth=measured-true_ntc
    with np.load(raw/'luan_train_control.npz',allow_pickle=False) as c:
        if c['n'].item()!=38176 or c['scale'].item()!=54611.:raise ValueError('Wrong Luan TRAIN control')
        luan_ntc=c['mean'][index(c['genes'],genes)]
    methods={'Luan_V5':luan-luan_ntc,'unchanged_TRAIN_control':np.zeros_like(truth)}
    with np.load(raw/'kolf.npz',allow_pickle=False) as kolf:
        ix=np.ix_(index(kolf['targets'],targets),index(kolf['genes'],genes))
        for key in SIX:
            methods[key]=kolf[key][ix].astype(float)
    with np.load(raw/'competitive_arc_reference_test100.npz',allow_pickle=False) as previous:
        ix=np.ix_(index(previous['targets'],targets),index(previous['genes'],genes))
        methods['Liu_original_linear']=previous['profiles'][ix].astype(float)
    with np.load(raw/'tail.npz') as tail:
        if sha256((raw/'tail.npz').read_bytes()).hexdigest()!='161af40cb0293ce1cdd77308c6653efb456589b59a1441c52a1b55a23052e980':raise ValueError('Changed frozen tail head')
        ix=np.ix_(index(tail['test_targets'],targets),index(tail['genes'],genes))
        methods['centered_tail']=tail['test'][ix].astype(float)
    # Every physical expression mean is nonnegative. Apply the same fixed rendering to all signed donors.
    for name in [*SIX,'Liu_original_linear','centered_tail']:
        methods[name+'_nonnegative']=np.maximum(0,pred_ntc+methods[name])-pred_ntc
    pds=published(raw/'arc_cell_eval_066.zip')
    metrics={}
    for name,delta in methods.items():
        mean=luan if name=='Luan_V5' else pred_ntc+delta
        ranks=pds(Profiles(truth,delta,targets,genes),metric='l1',exclude_target_gene=True)
        metrics[name]=dict(pds=[ranks[t] for t in targets],mae=np.abs(mean-measured).mean(axis=1).tolist(),
                           downstream_pearson=downstream_correlation(truth,delta,targets,genes).tolist(),
                           negative_mean_entries=int((mean<0).sum()))
    rng=np.random.default_rng(22111996)
    draws=rng.integers(len(targets),size=(5000,len(targets)))
    for name,values in metrics.items():
        values['summary']={};values['paired_against_Luan']={}
        for metric in ('pds','mae','downstream_pearson'):
            x=np.asarray(values[metric],float)
            diff=x-np.asarray(metrics['Luan_V5'][metric])
            values['summary'][metric]=float(x.mean())
            values['paired_against_Luan'][metric]=dict(mean=float(diff.mean()),interval=np.quantile(diff[draws].mean(axis=1),[.025,.975]).tolist())
    return dict(metrics=metrics,targets=targets,genes=len(genes),prediction_sha256=PREDICTION,
                train_control=int(train_n[0]),test_control=int(test_n[0]),test_cells=int(test_n[1:].sum()),
                train_median=train_median,test_median=test_median,
                input_sha256={x.name:sha256(x.read_bytes()).hexdigest() for x in (
                    raw/'arc_cell_eval_066.zip',raw/'official_test_means.npz',raw/'official_train_means.npz',
                    raw/'kolf.npz',raw/'competitive_arc_reference_test100.npz',raw/'luan_train_control.npz',raw/'tail.npz')})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('raw',type=Path)
    cli.add_argument('output',type=Path)
    a=cli.parse_args()
    report=score(a.raw)
    dump(a.output,report)
    for key,val in report['metrics'].items():print(key,val['summary'],flush=True)
