"""Audit the four matched PEGF/vehicle DAG mass-spectrometry contrasts against frozen lipid pools."""
import argparse
from itertools import combinations
from math import isclose,isfinite,log2
from pathlib import Path
from statistics import mean

from forecast_egf_dag_lipid import PLAN
from score_flat90_transfer import RESULTS,read_json,require,save,sha

WORKBOOK_SHA='9224171a627480d1fdf9629a41804adeee4779aa94805d43f477ef96c665b4cd'
SHEETS=['15  sec  stimulation','30 sec  stimulation','1  min  stimulation','2  min  stimulation']
REGISTER=RESULTS/'acute_egf_dag_joint_seal.json'


def compare_lipid(obs,control,cell,vehicle):
    require(len(obs)==len(control)==len(cell)==len(vehicle) and all(isfinite(x) and x>0 for seq in
            (obs,control,cell,vehicle) for x in seq),'Lipid measurements require finite positive amounts')
    o=[log2(x/y) for x,y in zip(obs,control)];p=[log2(x/y) for x,y in zip(cell,vehicle)]
    d=[x-y for x,y in zip(obs,control)];e=[x-y for x,y in zip(cell,vehicle)]
    largest=max(map(abs,d));model_largest=max(map(abs,e))
    shaped=[x/largest for x in d] if largest else None;shapee=[x/model_largest for x in e] if model_largest else None
    pairs=[(i,j) for i,j in combinations(range(len(d)),2) if d[i]!=d[j]]
    return dict(observed_folds=[x/y for x,y in zip(obs,control)],modeled_folds=[x/y for x,y in zip(cell,vehicle)],
                observed_log2=o,model_log2=p,fold_mae=mean(abs(x-y) for x,y in zip(o,p)),flat_mae=mean(map(abs,o)),
                sign_concordance=sum(x*y>0 for x,y in zip(d,e)),ordered_excess_pairs=[sum((d[i]-d[j])*(e[i]-e[j])>0
                                                                                       for i,j in pairs),len(pairs)],
                observed_excess_shape=shaped,model_excess_shape=shapee,
                shape_mae=mean(abs(x-y) for x,y in zip(shaped,shapee)) if shaped and shapee else None)


def register(book):
    require(sha(book)==WORKBOOK_SHA,'Unexpected DAG workbook')
    paths={str(h):RESULTS/f'acute_egf_dag_{h}h_freeze.json.gz' for h in (16,18)}
    for h,p in paths.items():
        r=read_json(p)
        require(r['withdrawal_h']==int(h) and r['minutes']==[0.,.25,.5,1.,2.] and r['plan_sha256']==sha(PLAN),
                'Different forecast clock or protocol')
    return dict(archive_member='Data Collection/Fig S1/Data  for  thesis  2 - DAG measurements.xlsx',
                workbook_sha256=WORKBOOK_SHA,forecast_sha256={h:sha(p) for h,p in paths.items()},
                scorer_sha256=sha(Path(__file__)),source_plan=sha(PLAN),minutes=[.25,.5,1.,2.],
                enrolled_sheets=SHEETS,dose_ng_ml=10,excluded_sheet='1  min  stimulation  40ng-ml')


def measurements(book):
    from fit_pip3_a66_transfer import workbook_cells
    aggregate=workbook_cells(book,'All  time  points');experiments=[];reported=[]
    for i,name in enumerate(SHEETS):
        cells=workbook_cells(book,name)
        groups=[]
        for label_column,v_column in [('A','B'),*([('F','G')] if i in (1,3) else [])]:
            label=' '.join(cells[label_column+'1'].split())
            require(label.startswith('Experiment ') and cells[label_column+'3'].strip().startswith('EGF1'),
                    'Unverified culture date or treatment identity')
            replicates=[cells[v_column+str(row)] for row in range(3,7)]
            normalized=cells[v_column+'9'];reference=cells[v_column+'10']
            require(isclose(mean(replicates),normalized,rel_tol=1e-6) and reference>0,
                    'Technical sample average does not reconstruct dated assay')
            groups.append(dict(record=label,technical_treated=replicates,normalized_treated=normalized,
                               normalized_vehicle=reference,fold=normalized/reference))
        experiments.append(groups)
        row=[2,7,11,16][i]
        require(aggregate['A'+str(row)].startswith('EGF') and aggregate['A'+str(row+1)].startswith('C'),
                'Combined dose group labels changed')
        o,z=aggregate['B'+str(row)],aggregate['B'+str(row+1)]
        require(isclose(o/z,mean(g['fold'] for g in groups),rel_tol=1e-6),'Day-level aggregate failed')
        reported.append(dict(normalized_EGF=o,normalized_mock=z,raw_EGF=aggregate['H'+str(row)],
                             raw_mock=aggregate['H'+str(row+1)],date_count=len(groups),source_rows=[row,row+1]))
    return experiments,reported


def score(book,expected):
    require(sha(REGISTER)==expected and read_json(REGISTER)==register(book),'Unsealed spectra or model')
    cultures,obs=measurements(book);scores={}
    for h in (16,18):
        d=read_json(RESULTS/f'acute_egf_dag_{h}h_freeze.json.gz')['arms'];scores[str(h)]={}
        for k in ('total','free'):
            scores[str(h)][k]={u:compare_lipid([r[u+'_EGF'] for r in obs],[r[u+'_mock'] for r in obs],
                                               d['EGF'][k][1:],d['vehicle'][k][1:]) for u in ('normalized','raw')}
    return dict(seal_sha256=expected,measured=obs,experiments=cultures,comparisons=scores,source_file_sha256=sha(book))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('register','score'))
    parser.add_argument('workbook',type=Path);parser.add_argument('--seal-sha')
    args=parser.parse_args();p=REGISTER if args.mode=='register' else RESULTS/'acute_egf_dag_independent_score.json.gz'
    save(p,register(args.workbook) if args.mode=='register' else score(args.workbook,args.seal_sha));print(sha(p))
