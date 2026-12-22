"""Protect the external fibroblast forecast, reconstruct both native endpoints, and score."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115_scores import metrics_program
from repeat_turnover_24h_transfer129_release import verify
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast132 import copenhagen,library_mapping,paired_backbones,philadelphia_sky
from repeat_turnover_sparse_source import save_json,save_npz


def preserve_stage(root,backup,repo,stage):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    if stage not in ('source','issue','result'):
        raise ValueError('Unknown protection stage')
    earlier=root.parent/'2026-12-08-repeat-protein-24h-transfer129'
    cohorts=json.loads((root/'cohorts.json').read_text())
    checked(root/'registration.md',cohorts['registration'])
    files={'study/'+n:root/n for n in ('cohorts.json','registration.md','acquire_files.py')}
    for name,h in cohorts['source_files'].items():
        files['study/source/'+name]=checked(root/'source'/name,h)
    for p in (repo/'scripts').glob('repeat_turnover_fibroblast132*.py'):
        files['repo/scripts/'+p.name]=p
    for sub in ('tests/test_repeat_turnover_fibroblast132.py','docs/repeat_turnover_fibroblast132_plan.md'):
        files['repo/'+sub]=repo/sub
    if stage in ('source','issue') and (root/'outcomes').exists():
        raise ValueError('An endpoint directory already exists before the protected forecast')
    if stage in ('issue','result'):
        verify(root,backup,'source')
        issued=verify(earlier,backup,'issue')
        prior=json.loads((earlier/'issued.json').read_text())
        path=checked(earlier/'forecasts.npz',prior['forecasts'])
        with np.load(path) as b:
            if b['values'].shape!=(1024,175) or b['names'][0]!='candidate' or len(set(b['ids']))!=1024:
                raise ValueError('Different complete common prediction panel')
        native=root/'forecasts.npz'
        if not native.exists():os.link(path,native)
        checked(native,digest(path))
        if stage=='issue':
            save_json(root/'issued.json',dict(family129_release=issued['release'],family129_issue=digest(earlier/'issued.json'),
                cohort=digest(root/'cohorts.json'),prediction=digest(native),methods=175,enrolled=1024,held_outcomes_decoded=0))
        for n in ('forecasts.npz','issued.json','source_restore.json'):files['study/'+n]=root/n
    if stage=='result':
        verify(root,backup,'issue')
        for n in ('issue_restore.json','results.json'):files['study/'+n]=root/n
        directories=['outcomes','scores','opaque']
        if (root/'remote').is_dir():
            directories.append('remote')
        for directory in directories:
            for p in (root/directory).iterdir():
                if p.is_file() and p.suffix not in ('.part','.chunk','.receiving'):
                    files['study/'+str(p.relative_to(root))]=p
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        snapshot=Path(tmp)/'snapshot';snapshot.mkdir();hashes={}
        for name,path in sorted(files.items()):
            dest=snapshot/name;dest.parent.mkdir(exist_ok=True,parents=True);clone_or_copy(path,dest);hashes[name]=digest(path)
        manifest=snapshot/'release.sha256';manifest.write_text(''.join(f'{h}  {n}\n' for n,h in hashes.items()))
        release=digest(manifest);saved=backup/'published_release_copies'/('protein_f132_'+stage+'_'+release[:12])
        preserve(snapshot,saved,release,len(hashes),backup,manifest.name)
    verify_signed_receipt(saved,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    save_json(root/(stage+'_restore.json'),dict(release=release,snapshot=str(saved),files=len(files),stage=stage))
    return verify(root,backup,stage)


def measure(root,backup,site):
    issue=verify(root,backup,'issue');registry=json.loads((root/'cohorts.json').read_text())
    source=root/'opaque';area=root/'outcomes';area.mkdir(exist_ok=True)
    with np.load(root/'forecasts.npz') as b:ids=b['ids']
    aliases=json.loads((root.parent/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())
    inputs={}
    for filename in (['copenhagen.tsv'] if site=='copenhagen' else ['philadelphia.sky','philadelphia.elib']):
        h=json.loads((source/(filename+'.json')).read_text())['sha256']
        inputs[filename]=digest(checked(source/filename,h))
    if site=='copenhagen':
        measurements,stats=copenhagen(source/'copenhagen.tsv',registry[site],ids,aliases['symbols'])
    elif site=='philadelphia':
        peaks,count=philadelphia_sky(source/'philadelphia.sky',registry[site])
        lookup=library_mapping(source/'philadelphia.elib',aliases['accessions'])
        measurements,stats=paired_backbones(peaks,lookup,ids)
        stats.update(physical=[registry[site]],native_peptide_nodes=count)
    else:
        raise ValueError(site)
    if not np.isfinite(measurements).any():
        raise ValueError('No unambiguous intensity pairs among enrolled proteins')
    out=area/(site+'.npz');save_npz(out,dict(ids=ids,physical=np.array(stats['physical']),measured=measurements))
    save_json(out.with_suffix('.json'),dict(predictions=issue['release'],physical_sources=inputs,output=digest(out),diagnostic=stats))


def score(root,backup):
    issued=verify(root,backup,'issue')
    with np.load(root/'forecasts.npz') as b:ids,methods,pred=b['ids'],b['names'],b['values']
    post=root.parent/'2026-12-07-repeat-tabdpt-gpu/post_reboot'
    spec=importlib.util.spec_from_file_location('proteins132_remote',post/'f37_common_genes/remote_score.py')
    service=importlib.util.module_from_spec(spec);spec.loader.exec_module(service)
    annotations=json.loads((root.parent/'2026-12-07-repeat-turnover-cambridge-nagoya/complexes.json').read_text())
    adapter=post/'transport/remote_capacity.py';observations={};clusters={};receipts={}
    for site in ('copenhagen','philadelphia'):
        path=root/'outcomes'/(site+'.npz');rec=json.loads(path.with_suffix('.json').read_text())
        if rec['predictions']!=issued['release']:raise ValueError('Wrong prediction release')
        checked(path,rec['output']);receipts[site]=digest(path.with_suffix('.json'))
        with np.load(path) as b:
            np.testing.assert_equal(b['ids'],ids);observations[site]=b['measured'];clusters[site]=b['physical']
    joint=np.isfinite(observations['copenhagen']).any(1)&np.isfinite(observations['philadelphia']).any(1)
    reports={};area=root/'scores';area.mkdir(exist_ok=True)
    for site,obs in observations.items():
        for scope,keep in [('all',np.ones(len(ids),bool)),('jointly_observed',joint)]:
            label=site+'_'+scope;path=area/(label+'.json')
            if not path.exists():
                b=stream_packet(y=obs[keep],pred=pred[keep],names=methods,draws=4096)
                counts=json.loads(remote(adapter,metrics_program(),'metrics',b))
                complex_stats=service.numerical(adapter,obs[keep],pred[keep],methods.tolist(),ids[keep],np.array(['control']*len(clusters[site])),
                  clusters[site],annotations,4096,nominee='candidate',alpha=.05/(132*133))
                save_json(path,dict(release=issued['release'],outcome=receipts[site],scores=counts,complex_and_culture=complex_stats))
            stored=json.loads(path.read_text())
            if stored['release']!=issued['release'] or stored['outcome']!=receipts[site]:raise ValueError('Changed frozen score')
            reports[label]=stored
    save_json(root/'results.json',dict(release=issued['release'],scopes=reports,primary='all',physical=receipts))


if __name__=='__main__':
    action=sys.argv[1];root,backup,repo=map(Path,sys.argv[2:5])
    if action in ('source','issue','result'):print(preserve_stage(root,backup,repo,action))
    elif action=='measure':measure(root,backup,sys.argv[5])
    elif action=='score':score(root,backup)
    else:raise ValueError(action)
