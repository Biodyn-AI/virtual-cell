"""Protect 24-hour source-only transfer forecasts and reopen only signed, already released outcomes."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115_scores import metrics_program
from repeat_turnover_16h_marginal import match_distribution
from repeat_turnover_24h_transfer129 import ENGINES,FAMILY
from repeat_turnover_arrested104_inputs import verify_unopened
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def assemble(root):
    sources=json.loads((root/'source.json').read_text());field=checked(root/'fixed.npz',sources['field'])
    with np.load(field) as f:ids,names,values,reference,baseline=f['ids'],f['names'].tolist(),f['values'],f['reference'],f['baseline']
    columns=list(values.T);originals={};stage=root/'originals/public'
    for role in ('direct','residual'):
        for engine in ('conventional',*ENGINES):
            file=stage/(role+'_'+engine+'.npz');side=file.with_suffix('.json');m=json.loads(side.read_text())
            if m['packet']!=sources['cases'][role] or m['held_values_decoded'] or m['independent_repeat']!=m['output'] or m['source']!=sources['plan']:
                raise ValueError('Different source of historical forecasts')
            checked(file,m['output']);originals[file.name]=digest(side)
            with np.load(file) as b:
                np.testing.assert_equal(b['ids'],ids)
                for name,p in zip(b['names'],b['values'].T,strict=True):
                    value=np.clip(p+(baseline if role=='residual' else 0),0,1);label='native/'+role+'/'+engine+'/'+name
                    names.extend((label,'matched/'+label));columns.extend((value,match_distribution(value,reference)))
    if len(set(names))!=len(names) or len(names)!=175 or names[0]!='candidate':raise ValueError(f'Incomplete fixed comparison ({len(names)})')
    full=np.column_stack(columns)
    if not np.isfinite(full).all() or full.min()<0 or full.max()>1:raise ValueError('Invalid native protein fractions')
    target=root/'forecasts.npz';save_npz(target,dict(ids=ids,names=np.array(names),values=full))
    save_json(root/'issued.json',dict(forecasts=digest(target),plan=sources['plan'],rosters=sources['rosters'],
              sources=digest(root/'source.json'),fitted=originals,methods=len(names),held_values_decoded=0))


def verify(root,backup,stage):
    sys.path.insert(0,str(backup));from create_recovery import signer_fingerprint,verify_signed_receipt
    m=json.loads((root/(stage+'_restore.json')).read_text());archive=Path(m['snapshot']);verify_signed_receipt(archive,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    manifest=checked(archive/'data/release.sha256',m['release'])
    for line in manifest.read_text().splitlines():
        expected,name=line.split('  ',1);checked(archive/'data'/name,expected)
        if name.startswith('study/'):checked(root/name[6:],expected)
    return m


def protect(studies,backup,repo,stage):
    root=studies/FAMILY;past=studies/'2026-12-08-repeat-protein-16h-transfer';legacy=studies/'2026-12-07-repeat-turnover-cambridge-nagoya'
    sys.path.insert(0,str(backup));from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    if stage not in ('source','issue','result'):raise ValueError('Unknown protection stage')
    if stage in ('source','issue'):verify_unopened(legacy)
    src=json.loads((root/'source.json').read_text());files={}
    for name in ('registration.md','source.json','fixed.npz','panels.npz','originals/source_packets.json'):
        files['study/'+name]=root/name
    for p in (root/'originals').glob('*_packet.*'):files['study/originals/'+p.name]=p
    for rel,h in src['sources'].items():
        p=checked(Path(rel),h);files['historical/'+str(p.relative_to(studies))]=p
    for p in (past/'atlas.json',past/'gene_identifiers.json',past/'rank_marginal/field.npz',past/'rank_marginal/issued.json',past/'issue_restore.json',legacy/'complexes.json'):
        files['historical/'+str(p.relative_to(studies))]=p
    for p in (*repo.glob('scripts/repeat_turnover_24h_transfer129*.py'),*repo.glob('tests/test_repeat_turnover_24h_transfer129*.py'),*repo.glob('docs/repeat_turnover_24h_transfer129*.md')):
        files['repo/'+str(p.relative_to(repo))]=p
    if stage in ('issue','result'):
        verify(root,backup,'source')
        if stage=='issue':assemble(root)
        for name in ('issued.json','forecasts.npz','source_restore.json','verified_remote.json','source_packets.tar'):
            files['study/'+name]=root/name
        for folder in ('originals/public','runs','repro','spilled','single','native_layout'):
            for p in (root/folder).rglob('*'):
                if p.is_file() and p.suffix in ('.npz','.json','.py'):files['study/'+str(p.relative_to(root))]=p
        for p in (root/'dispatch_runpod.py',root/'dispatch_native_spilled.py',root/'dispatch_single_verified.py',root/'dispatch_native_layout.py'):
            files['study/'+p.name]=p
    if stage=='result':
        verify(root,backup,'issue')
        for p in (root/'results.json',root/'issue_restore.json',*(root/'scores').glob('*.json')):files['study/'+str(p.relative_to(root))]=p
        for site in ('cambridge','nagoya'):
            p=legacy/(site+'_truth.npz');files['receivers/'+p.name]=p
        p=repo/'results/repeat_turnover_24h_transfer129_summary.json';files['repo/results/'+p.name]=p
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        snapshot=Path(tmp)/'snapshot';snapshot.mkdir();hashes={}
        for k,p in sorted(files.items()):
            dst=snapshot/k;dst.parent.mkdir(parents=True,exist_ok=True);clone_or_copy(p,dst);hashes[k]=digest(p)
        manifest=snapshot/'release.sha256';manifest.write_text(''.join(f'{h}  {n}\n' for n,h in hashes.items()));h=digest(manifest)
        saved=backup/'published_release_copies'/('protein_f129_'+stage+'_'+h[:12]);preserve(snapshot,saved,h,len(hashes),backup,manifest.name)
    verify_signed_receipt(saved,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    if stage in ('source','issue'):verify_unopened(legacy)
    save_json(root/(stage+'_restore.json'),dict(release=h,snapshot=str(saved),files=len(files),stage=stage))
    return verify(root,backup,stage)


def score(studies,backup,repo):
    root=studies/FAMILY;post=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot';legacy=studies/'2026-12-07-repeat-turnover-cambridge-nagoya';other=studies/'2026-12-08-repeat-arrested-rate-turnover'
    proof=verify(root,backup,'issue')
    if not (other/'results_recovery.json').exists():raise ValueError('The original two studies must first complete their registered evaluations')
    source=json.loads((legacy/'scores.json').read_text());measurements={};physical={};clocks={};evidence={};panels={}
    with np.load(root/'forecasts.npz') as b:all_ids,names,pred=b['ids'],b['names'],b['values']
    with np.load(root/'panels.npz') as b:panels=dict(b)
    for site in ('cambridge','nagoya'):
        path=checked(legacy/(site+'_truth.npz'),source['sites'][site]['truth_sha256']);evidence[site]=digest(path)
        with np.load(path) as t,np.load(legacy/(site+'_local.npz')) as x:
            np.testing.assert_equal(t['ids'],x['ids']);np.testing.assert_equal(t['physical'],x['physical'])
            pos={g:i for i,g in enumerate(x['ids']) if not x['anchor'][i]};obs=np.full((len(all_ids),len(t['physical'])),np.nan)
            for i,g in enumerate(all_ids):
                if g in pos:obs[i]=t['late'][pos[g]]
            measurements[site]=obs;physical[site]=t['physical'];clocks[site]=x['condition']
    version=importlib.util.spec_from_file_location('external_turnover_remote_score',post/'f37_common_genes/remote_score.py');runner=importlib.util.module_from_spec(version);version.loader.exec_module(runner)
    adapter=post/'transport/remote_capacity.py';annotations=json.loads((legacy/'complexes.json').read_text());reports={};folder=root/'scores';folder.mkdir(exist_ok=True)
    common=np.isin(all_ids,panels['common']);measured=common&np.isfinite(measurements['cambridge']).any(1)&np.isfinite(measurements['nagoya']).any(1)
    for site in measurements:
        obs=measurements[site];reports[site]={}
        for name,keep in [('jointly_held',common),('entire_site',np.isin(all_ids,panels[site])),('jointly_observed',measured)]:
            dest=folder/(site+'_'+name+'.json')
            if not dest.exists():
                payload=stream_packet(y=obs[keep],pred=pred[keep],names=names,draws=4096)
                summary=json.loads(remote(adapter,metrics_program(),'metrics',payload))
                strata=runner.numerical(adapter,obs[keep],pred[keep],names.tolist(),all_ids[keep],clocks[site],physical[site],annotations,6000,nominee='candidate',alpha=.05/(129*130))
                save_json(dest,dict(issue=proof['release'],endpoint=evidence[site],summary=summary,complexes=strata))
            report=json.loads(dest.read_text());assert report['issue']==proof['release'] and report['endpoint']==evidence[site];reports[site][name]=report
    save_json(root/'results.json',dict(issue=proof['release'],primary='jointly_held',sites=reports,physical=evidence))
    save_json(repo/'results/repeat_turnover_24h_transfer129_summary.json',dict(issue=proof['release'],output=digest(root/'results.json'),primary={k:v['jointly_held'] for k,v in reports.items()}))


if __name__=='__main__':
    action=sys.argv[1];studies,backup,repo=(Path(p).resolve() for p in sys.argv[2:]);root=studies/FAMILY
    if action=='follow':
        while not all((root/'originals/public'/(r+'_'+e+'.json')).exists() for r in ('direct','residual') for e in ('conventional',*ENGINES)):time.sleep(20)
        if not (root/'issue_restore.json').exists():protect(studies,backup,repo,'issue')
        while not (studies/'2026-12-08-repeat-arrested-rate-turnover/results_recovery.json').exists():time.sleep(20)
        if not (root/'results.json').exists():score(studies,backup,repo)
        if not (root/'result_restore.json').exists():protect(studies,backup,repo,'result')
    elif action=='score':score(studies,backup,repo)
    else:print(protect(studies,backup,repo,action))
