"""Score the prespecified uncommon panel against the sealed gastric CRISPRi rankings."""
import argparse
import json
from pathlib import Path
import numpy as np
from fresh_organoid_gastric_score import rank_metrics
from organoid_nomination_v2 import STUDY
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def score(root):
    study=root/'analyses/2026-12-05-fresh-organoid-gastric';folder=root/'analyses'/STUDY
    original=json.loads((study/'scores.json').read_text());lock=json.loads((study/'global_seal.json').read_text());forecast=folder/'fresh_gastric.npz'
    if digest(forecast)!=lock['files']['nomination_fresh_gastric.npz'] or digest(study/'actual.npz')!=original['observations_sha256']:raise ValueError('Outcome or nomination hash differs from seal')
    bank={}
    with np.load(study/'actual.npz') as z:actual=z['values']; observed_genes=z['genes'];flag=z['defect']
    with np.load(study/'empirical.npz') as b:bank.update({name:(b['genes'],v) for name,v in zip(b['methods'],b['values'])})
    with np.load(study/'weke/native-forecasts.npz') as b:
        bank['WEKE_effect']=(b['genes'],b['original_effect']);bank['WEKE_essentiality_probability']=(b['genes'],-b['original_p'])
    with np.load(study/'trplet/canonical/new_organoid_predictions.npz') as b:bank['TrPLet']=(b['genes'],b['p'])
    with np.load(forecast) as b:
        uncommon=set(b['genes'][b['frequency']<=.25]); ids=b['ids'];
        for k in ('broad_individual','broad_static'):bank['nomination_'+k]=(b['genes'],-b[k])
    panels={}
    for key,prior in original['panels'].items():
        genes=np.array(sorted(set(prior['genes']) & uncommon));cols=axis_map(observed_genes,genes);methods={}
        for name,(axis,forecasts) in bank.items():
            if key=='expanded_without_trplet' and name=='TrPLet':continue
            j=axis_map(axis,genes);entries={}
            for i,ident in enumerate(ids):
                entries[ident]={}
                for label,row in zip(('consensus','replicate1','replicate2'),actual):
                    p=forecasts[i,j];v=rank_metrics(row[cols],p,flag[cols]); v['author_defects_in_top100']=int(flag[cols][np.argsort(p,kind='stable')[:100]].sum());entries[ident][label]=v
            methods[name]=entries
        panels[key]=dict(genes=len(genes),measured_defects=int(flag[cols].sum()),methods=methods)
    report=dict(forecast_sha256=digest(forecast),outcome_sha256=digest(study/'actual.npz'),genes_from='historical prevalence <= 25%',panels=panels)
    (folder/'fresh_gastric_scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);score(p.parse_args().root)
