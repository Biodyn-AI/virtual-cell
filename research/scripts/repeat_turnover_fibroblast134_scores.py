"""Score the fixed donor-informed fibroblast supplement after the original two-site primary readout."""
import importlib.util
import inspect
import io
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115_scores import metrics_program
from repeat_turnover_24h_transfer129_release import verify
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast134 import protect
from repeat_turnover_sparse_source import save_json


def coverage_scores(observations,predictions,names,coverage):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);target=np.nanmedian(observations,axis=1)
    panels={}
    for n in (0,1,2):
        enrolled=coverage.sum(1)==n;ok=np.isfinite(target)&enrolled
        panel=dict(enrolled=int(enrolled.sum()),observed=int(ok.sum()))
        if ok.any():
            error=abs(predictions[ok]-target[ok,None]).mean(0);panel['mae']=dict(zip(names,error.tolist()))
            k=1+int(np.argmin(error[1:]));panel.update(competing_method=names[k],gain=float(error[k]-error[0]))
        panels[n]=panel
    return panels


def score(studies,backup,repo):
    root=studies/'2026-12-08-repeat-fibroblast-donor134';primary=studies/'2026-12-08-repeat-fibroblast-protein132'
    while not (root/'issue_restore.json').exists() or not (primary/'results.json').exists():time.sleep(10)
    supplement=verify(root,backup,'issue');plan=json.loads((root/'issued.json').read_text())
    original=verify(primary,backup,'issue');held=json.loads((primary/'results.json').read_text())
    if not supplement['before_primary_release'] or held['release']!=original['release']:raise ValueError('Different source order')
    post=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot';adapter=post/'transport/remote_capacity.py'
    module=importlib.util.spec_from_file_location('remote_protein134',post/'f37_common_genes/remote_score.py');service=importlib.util.module_from_spec(module);module.loader.exec_module(service)
    annotations=json.loads((studies/'2026-12-07-repeat-turnover-cambridge-nagoya/complexes.json').read_text())
    with np.load(checked(root/'forecasts.npz',plan['forecasts'])) as f:
        ids,names,pred,coverage=f['ids'],f['names'],f['values'],f['donor_coverage']
    obs={};physical={};paths={'study/issue_restore.json':root/'issue_restore.json','study/issued.json':root/'issued.json','study/forecasts.npz':root/'forecasts.npz',
        'physical/primary.json':primary/'results.json','repo/score.py':Path(__file__),'repo/protocol.md':repo/'docs/repeat_turnover_fibroblast134_plan.md'}
    for site in ('copenhagen','philadelphia'):
        note=primary/'outcomes'/(site+'.json');file=note.with_suffix('.npz');checked(note,held['physical'][site]);meta=json.loads(note.read_text())
        paths['endpoints/'+file.name]=checked(file,meta['output']);paths['endpoints/'+note.name]=note
        with np.load(file) as s:np.testing.assert_equal(s['ids'],ids);obs[site]=s['measured'];physical[site]=s['physical']
    joint=np.isfinite(obs['copenhagen']).any(1)&np.isfinite(obs['philadelphia']).any(1)
    area=root/'scores';area.mkdir(exist_ok=True);summary={}
    subset_program='import warnings,sys,io,json\nimport numpy as np\n'+inspect.getsource(coverage_scores)+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
 print(json.dumps(coverage_scores(b['y'],b['pred'],b['names'].tolist(),b['coverage'])))
"""
    for site,m in obs.items():
        summary[site]={}
        for label,valid in [('enrolled',np.ones(len(ids),bool)),('joint',joint)]:
            file=area/(site+'_'+label+'.json')
            if not file.exists():
                stats=json.loads(remote(adapter,metrics_program(),'metrics',stream_packet(y=m[valid],pred=pred[valid],names=names,draws=4096)))
                groups=json.loads(remote(adapter,subset_program,'coverage',stream_packet(y=m[valid],pred=pred[valid],names=names,coverage=coverage[valid])))
                blocks=service.numerical(adapter,m[valid],pred[valid],names.tolist(),ids[valid],np.array(['control']*len(physical[site])),physical[site],annotations,4096,nominee='candidate',alpha=.05/(134*135))
                save_json(file,dict(issue=supplement['release'],endpoint=held['physical'][site],scope=label,score=stats,coverage=groups,complexes=blocks))
            paths['study/scores/'+file.name]=file;r=json.loads(file.read_text())
            if r['issue']!=supplement['release'] or r['endpoint']!=held['physical'][site]:raise ValueError('Source of score changed')
            stats=r['score'];summary[site][label]=dict(observed=stats['observed'],enrolled=stats['enrolled'])
            if stats['observed']:
                scores=stats['score'];nom=scores['candidate']['mae'];abl=scores['w0/candidate']['mae']
                summary[site][label].update(mae=nom,strongest=stats['strongest'],strongest_mae=scores[stats['strongest']]['mae'],gain=stats['gain'],
                      rank=1+sum(v['mae']<nom-1e-12 for v in scores.values()),ablated_mae=abl,conditional_gain=abl-nom,
                      interval=stats['uncertainty']['culture_and_gene']['strongest_interval95'],full=digest(file))
    final=dict(issue=supplement['release'],primary=original['release'],donor_coverage=plan['coverage'],sites=summary,physical={k:v.tolist() for k,v in physical.items()})
    save_json(root/'results.json',final);save_json(repo/'results/repeat_turnover_fibroblast134_summary.json',final)
    paths['study/results.json']=root/'results.json';save_json(root/'result_restore.json',protect(root,backup,'result',paths))


if __name__=='__main__':score(*(Path(p).resolve() for p in sys.argv[1:4]))
