"""Package the routed implementation and verify it on previously frozen component matrices."""
import argparse
import json
from pathlib import Path
import tarfile
import numpy as np
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_library_shrink_data import P,S,A,STUDY,RESERVE
from predict_pancrispr_library_route import RULE,route_existing


def run(root):
    p=Path(__file__).resolve().parents[1];a=root/'analyses';d=a/STUDY;u=a/A/'portable-union'
    with np.load(d/'development.npz') as z:
        names=z['qids'];labels=z['qlibs'];cohorts=z['cohort']
    rates={};parts=[]
    for tag,study in [('first',P),('second',S),('reserve',RESERVE)]:
        rows=np.flatnonzero(cohorts==tag);ids=names[rows];libs=labels[rows]
        if tag=='reserve':
            ref=a/RESERVE/'reserve_forecasts.npz';srcfile=ref
        else:
            ref=a/A/'portable_verification_complete.npz';srcfile=a/study/'global_forecasts.npz'
        with np.load(ref) as f,np.load(a/study/'held.npz') as h:
            genes=h['genes'];observed=h['observed'][axis_map(h['ids'],ids)];ri=axis_map(f['ids'],ids);gi=axis_map(f['genes'],genes)
            pred,rule=route_existing(libs,f['methods'],f['forecasts'][:,ri][:,:,gi])
        # For the original 71, compare the portable reconstruction to the source
        # bank for each branch. The reserve bank was sealed from original code.
        difference={}
        for lib,method in RULE.items():
            ix=np.flatnonzero(libs==lib)
            original=srcfile if lib=='Avana' or tag=='reserve' else a/A/'symmetric_forecasts.npz'
            with np.load(original) as b:
                m=b['methods'].tolist() if 'methods' in b else ['symmetric_'+n for n in b['names']]
                expect=b['forecasts'][m.index(method)][np.ix_(axis_map(b['ids'],ids[ix]),axis_map(b['genes'],genes))]
                difference[lib]=float(np.max(np.abs(pred[ix]-expect)))
                if difference[lib]>1e-5:raise ValueError('Portable router differs from original bank')
        errors=np.nanmean(np.abs(pred-observed),axis=1)
        rates[tag]={'patients':len(ids),'mae':float(errors.mean()),'library_maximum_replay_error':difference,'reference_sha256':digest(ref)}
        parts.append((ids,libs,genes,pred,errors))
    with np.load(d/'route_example_predictions.npz') as small:
        ids=np.concatenate([q[0] for q in parts]);out=np.row_stack([q[3] for q in parts]);genes=parts[0][2]
        expected=out[np.ix_(axis_map(ids,small['ids']),axis_map(genes,small['genes']))];diff=np.abs(expected-small['fitness'])
        mixed={lib:float(diff[small['library']==lib].max()) for lib in RULE}
        if max(mixed.values())>1e-5:raise ValueError('Fresh mixed-library inference failed')
    scores=json.loads((d/'library_shrink_scores.json').read_text());loss=np.array(scores['donor_mae']);routed=np.concatenate([q[4] for q in parts]);
    if list(ids)!=scores['ids']:raise ValueError('Different 88-patient comparison')
    draws=np.random.default_rng(411224).multinomial(len(ids),np.ones(len(ids))/len(ids),size=10000)/len(ids)
    reduction=(loss@draws.T).min(0)-routed@draws.T
    rates['all88']={'mae':float(routed.mean()),'strongest_single':scores['methods'][np.argmin(loss.mean(1))],
                    'strongest_single_mae':float(loss.mean(1).min()),'reselected_ci95':np.quantile(reduction,[.025,.975]).tolist()}
    target=d/'library_route_predictor.tar.gz'
    files=[f for f in u.iterdir() if f.is_file()];files.extend([p/'scripts/predict_pancrispr_library_route.py',p/'docs/pancrispr_library_route_usage.md',d/'route_example.npz'])
    with tarfile.open(target,'w:gz',compresslevel=3) as tar:
        for f in sorted(files):tar.add(f,arcname=f.name)
    receipt=dict(archive_sha256=digest(target),bytes=target.stat().st_size,files={f.name:digest(f) for f in files},
                 rules=RULE,cohorts=rates,live_mixed_query_maximum_errors=mixed,live_query_sha256=digest(d/'route_example.npz'),live_effect_sha256=digest(d/'route_example_predictions.npz'))
    (d/'route_verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(rates,mixed)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
