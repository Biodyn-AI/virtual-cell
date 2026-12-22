"""Transfer the unchanged joint H1 forecast to both pooled hpES10 perturbation screens."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from competitive_arc_reference_external import evaluate
from competitive_arc_reference_external_cells import read_profiles
from competitive_arc_reference_kolf import EXTERNAL_TARGETS,add_donors
from competitive_arc_reference_pds import compare_ranks
from competitive_crispri import dump,load
from competitive_de_rank import split_names
from competitive_de_rank_joint_predict import predict
from competitive_luan import index


def freeze(package,raw,subsets,out):
    out.mkdir(parents=True,exist_ok=False)
    reg=load(raw/'axis.json.gz');targets=list(EXTERNAL_TARGETS);genes=reg['genes']
    rows=index(reg['targets'],targets)
    banks=add_donors(raw,subsets,reg['targets'],genes)
    np.savez_compressed(out/'donors.npz',targets=np.array(targets),genes=np.array(genes),
                        **{k:x[rows] for k,x in banks.items()})
    predict(package,targets,None,out/'forecast.json.gz',out/'donors.npz')
    forecast=load(out/'forecast.json.gz')
    seen={s:[t for t in targets if t in split_names(raw,s)] for s in ('Training','Validation','Test')}
    dump(out/'seal.json.gz',dict(targets=targets,h1_overlap=seen,genes=len(genes),
                                 selected=forecast['selected'],selected_sha256=sha256((package/'workspace/results/competitive_de_rank_joint_selected.json.gz').read_bytes()).hexdigest(),
                                 forecasts_sha256=sha256((out/'forecast.json.gz').read_bytes()).hexdigest()))


def score(frozen,raw,previous,tail,quant,source_ref,out):
    receipt=load(frozen/'seal.json.gz');forecasts=load(frozen/'forecast.json.gz')
    if sha256((frozen/'forecast.json.gz').read_bytes()).hexdigest()!=receipt['forecasts_sha256']:raise ValueError('Unsealed Keshet forecasts')
    targets=receipt['targets'];genes=forecasts['genes'];old=load(previous)['states']
    bank={'joint':np.stack([forecasts['targets'][t]['mean_difference'] for t in targets])}
    with np.load(tail) as t,np.load(quant) as q,np.load(source_ref) as r:
        for f,tkey,key,outkey in [(t,'external_targets','external','centered_tail'),(q,'external_targets','external_liu','quantitative_liu'),
                                  (r,'targets','liu_six_calibrated_selected_gain','liu_six_calibrated_selected_gain'),
                                  (r,'targets','fitted_six_selected_gain','fitted_six_selected_gain')]:
            bank[outkey]=f[key][np.ix_(index(f[tkey],targets),index(f['genes'],genes))]
    bank['zero']=np.zeros_like(bank['joint'])
    states={}
    for state in ('primed_pooled','naive_pooled'):
        y=read_profiles(raw/(state+'.tsv.gz'),genes,targets);shared=np.isfinite(y).all(axis=0)
        report=evaluate(y,targets,genes,bank)
        for key,x in bank.items():
            errors=np.abs(x[:,shared]-y[:,shared]).mean(axis=1)
            report['scores'][key].update(mae=float(errors.mean()),per_target_mae=errors.tolist())
            if key!='joint':
                old_score=old[state]['scores'][key]
                if (report['scores'][key]['per_target']!=old_score['per_target'] or
                        not np.isclose(report['scores'][key]['mae'],old_score['mae'],rtol=1e-8,atol=1e-8)):
                    raise ValueError('Reference score or matched units changed')
        report['paired_joint_ranks']={k:compare_ranks(report['scores']['joint']['per_target'],v['per_target']) for k,v in report['scores'].items() if k!='joint'}
        report['original_cells']=old[state]['file_cells'];report['median_library_size']=old[state]['median_depth']
        states[state]=report
    dump(out,dict(forecast=receipt,states=states,previous_reference_sha256=sha256(previous.read_bytes()).hexdigest()))
    for state,v in states.items():print(state,{k:(x['mean_pds'],x['top1'],x['mae'],x['mean_correlation']) for k,x in v['scores'].items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest='mode',required=True)
    for k,names in [('freeze',('package','raw','subsets','output')),('score',('frozen','raw','previous','tail','quantitative','reference','output'))]:
        child=sub.add_parser(k)
        for name in names:child.add_argument(name,type=Path)
    a=cli.parse_args()
    if a.mode=='freeze':freeze(a.package,a.raw,a.subsets,a.output)
    else:score(a.frozen,a.raw,a.previous,a.tail,a.quantitative,a.reference,a.output)
