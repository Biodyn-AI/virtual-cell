"""Recompute every historical probability score and cold-restore the optical source and model banks."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


def independent(bank,outcome,reported):
    with np.load(bank) as b,np.load(outcome) as target:
        np.testing.assert_equal(target['ids'],b['ids']);use=target['observed'];y=target['target'][use];width=b['width'][use]
        direct=b['direct'][:,use];points=b['points'][use];shapes=b['shapes'][:,use]
        shapes_names=b['shape_names'].tolist();locations=b['names'].tolist();checked=0;worst=0.
        def verify(name,curve):
            entry=reported[name];delta=y[:,None]-curve;quantiles=np.arange(1,10)/10
            # Independent absolute-value form of the pinball loss.
            loss=(abs(delta)/2+(quantiles-.5)*delta).mean(1)
            actual=[loss.mean(),np.mean(loss/width),np.mean((curve[:,0]<=y)&(y<=curve[:,-1])),
                    (curve[:,-1]-curve[:,0]).mean(),np.mean((curve[:,-1]-curve[:,0])/width),*(delta<=0).mean(0)]
            reference=[entry[k] for k in ('raw_pinball','normalized_pinball','coverage80','width80','normalized_width80')]
            difference=max(abs(np.asarray(actual)-np.asarray(reference+entry['fraction_at_or_below'])))
            if difference>1e-8:raise ValueError((name,difference))
            return difference
        for name,curve in zip(b['direct_names'],direct,strict=True):
            worst=max(worst,verify(name+'/native',curve));checked+=1
        for name,curve in zip(shapes_names,shapes,strict=True):
            for loc,median in zip(locations,points.T,strict=True):
                worst=max(worst,verify(name+'/'+loc,median[:,None]+curve));checked+=1
        if checked!=len(reported):raise ValueError('Different complete historical field')
        return dict(checked=checked,maximum_absolute_difference=float(worst),observed=int(use.sum()))


def recover(studies,backup,repo):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,digest,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    from repeat_turnover_sparse_source import save_json

    parent=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';root=parent/'p21_probabilistic_development';native=parent/'p21_paired_5gy'
    release=json.loads((root/'results.json').read_text());files={};checks={}
    for group,record in release['groups'].items():
        src=native/(group+'_outcomes.npz');out=root/(group+'_issued.npz')
        if (digest(src),digest(out))!=(record['outcome'],record['output']):raise ValueError('Changed optical receiver or forecast')
        checks[group]=independent(out,src,record['scores']['metrics'])
        files['physical/'+src.name]=src
        earlier=json.loads((root/(group+'_input.json')).read_text())
        for name,expected in earlier['physical_sources'].items():
            path=Path(name)
            if digest(path)!=expected:raise ValueError('Changed physical or public source')
            files['earlier/'+str(path.relative_to(parent))]=path
    save_json(root/'independent.json',checks)
    for p in root.iterdir():
        if p.suffix in ('.npz','.json') and p.name!='recovery.json':files['probability/'+p.name]=p
    for p in ('docs/repeat_p21_probability_development.md','docs/repeat_p21_probability_results.md','results/repeat_p21_probability_full.json.gz',
              'results/repeat_p21_probability_summary.json','scripts/repeat_p21_probability.py','scripts/repeat_p21_probability_review.py',
              'scripts/repeat_p21_probability_recovery.py','tests/test_repeat_p21_probability.py','scripts/repeat_p53_feedback.py'):
        files['repo/'+p]=repo/p
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        stage=Path(tmp)/'p21_probability';stage.mkdir();records={}
        for n,p in sorted(files.items()):
            target=stage/n;target.parent.mkdir(parents=True,exist_ok=True);clone_or_copy(p,target);records[n]=digest(p)
        manifest=stage/'release.sha256';manifest.write_text(''.join(f'{v}  {n}\n' for n,v in records.items()))
        checksum=digest(manifest);destination=backup/'published_release_copies'/('p21_probability_'+checksum[:12])
        preserve(stage,destination,checksum,len(records),backup,manifest.name)
    verify_signed_receipt(destination,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for n,h in {**records,'release.sha256':checksum}.items():
        if digest(destination/'data'/n)!=h:raise ValueError('Cold scientific restore differs')
    proof=dict(release=checksum,snapshot=str(destination),files=len(records),bytes=sum(p.stat().st_size for p in files.values()),
               independently_verified=sum(g['checked'] for g in checks.values()),maximum_difference=max(g['maximum_absolute_difference'] for g in checks.values()))
    save_json(root/'recovery.json',proof);return proof


if __name__=='__main__':print(recover(*(Path(p).resolve() for p in sys.argv[1:4])))
