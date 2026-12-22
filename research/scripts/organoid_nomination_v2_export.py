"""Export the source-only expression reference and numerically seal new external RNA queries."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from organoid_nomination_v2 import STUDY, conventional_reference
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from predict_organoid_nomination_v2 import source_transfer, predict, read_query, top


def export(root):
    studies=root/'analyses'; study=studies/STUDY
    with np.load(study/'eligibility.npz') as z:genes=z['genes']; freq=z['events']/z['observed']
    rna,x,y,_,_=conventional_reference(studies)
    np.savez_compressed(study/'reference.npz',rna=rna,x=x,y=y,genes=genes,targets=axis_map(rna,genes),frequency=freq)


def freeze_query(study,query,output):
    if output.exists() or output.with_suffix('.json').exists():raise ValueError('An external query freeze already exists')
    seal=json.loads((study/'seal.json').read_text())
    for key in ('broad_parameters.npz','sanger_parameters.npz','eligibility.npz'):
        if digest(study/key)!=seal['files'][key]:raise ValueError('Historical parameter seal differs')
    with np.load(study/'reference.npz') as b, np.load(query) as q:
        ids,x=read_query(q,b['rna']); genes=b['genes'];freq=b['frequency']
        external=source_transfer(b['x'],b['y'],x)[:,b['targets']]
    forecasts={}
    for lab in ('broad','sanger'):
        with np.load(study/(lab+'_parameters.npz')) as p:
            np.testing.assert_array_equal(p['genes'],genes)
            forecasts[lab+'_individual']=predict(p,external)
            forecasts[lab+'_static']=predict(p,external,True)
    eligible=freq<=.25
    np.savez_compressed(output,genes=genes,ids=ids,frequency=freq,**forecasts,
                        nominations_25=genes[eligible][top(forecasts['broad_individual'][:,eligible],genes[eligible],100)])
    record=dict(utc=datetime.now(timezone.utc).isoformat(),query_sha256=digest(query),sha256=digest(output),
                parameter_seal=digest(study/'seal.json'),reference_sha256=digest(study/'reference.npz'),genes=len(genes),ids=ids.tolist(),
                methods=list(forecasts),primary='broad_individual',ablation='broad_static',direction='Higher probability means more depletion. Use minus probability to rank measured fitness.',
                endpoints='Primary is Spearman correlation with the receiving study’s primary fitness endpoint on its prespecified shared panel. Also score recall of the 100 strongest depletions. Repeat on the predeclared 25% prevalence subset as secondary. Compare original empirical/TrPLet/WEKE and static where covered.')
    output.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest='stage',required=True)
    p=sub.add_parser('export');p.add_argument('root',type=Path)
    f=sub.add_parser('query');f.add_argument('study',type=Path);f.add_argument('query',type=Path);f.add_argument('output',type=Path)
    args=cli.parse_args()
    if args.stage=='export':export(args.root)
    else:freeze_query(args.study,args.query,args.output)
