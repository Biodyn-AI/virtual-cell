"""Issue and verify a historical donor-informed supplement on an untouched fibroblast field."""
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_residual_transfer import forecasts
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def measured_donors(boston,colorado):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        medians=np.column_stack([np.nanmedian(site,axis=1) for site in (boston,colorado)])
        if np.any((medians<0)|(medians>1)):raise ValueError('Historical isotope fraction outside the native unit')
        average=np.nanmean(medians**1.5,axis=1)
    return average[:,None],np.isfinite(medians)


def protect(root,backup,stage,paths):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        snapshot=Path(tmp)/'snapshot';snapshot.mkdir();hashes={}
        for name,path in sorted(paths.items()):
            dest=snapshot/name;dest.parent.mkdir(exist_ok=True,parents=True);clone_or_copy(path,dest);hashes[name]=digest(path)
        manifest=snapshot/'release.sha256';manifest.write_text(''.join(f'{h}  {n}\n' for n,h in hashes.items()))
        release=digest(manifest);saved=backup/'published_release_copies'/('protein_f134_'+stage+'_'+release[:12])
        preserve(snapshot,saved,release,len(paths),backup,manifest.name)
    verify_signed_receipt(saved,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for name,h in hashes.items():checked(saved/'data'/name,h)
    return dict(release=release,snapshot=str(saved),files=len(paths),stage=stage)


def issue(studies,backup,repo):
    root=studies/'2026-12-08-repeat-fibroblast-donor134';root.mkdir(exist_ok=True)
    primary=studies/'2026-12-08-repeat-fibroblast-protein132'
    donor=studies/'2026-12-08-repeat-protein-16h-transfer';original=studies/'2026-12-08-repeat-protein-24h-transfer129'
    protocol=repo/'docs/repeat_turnover_fibroblast134_plan.md'
    early=not any((primary/n).exists() for n in ('issue_restore.json','remote','outcomes'))
    if not early:raise ValueError('The primary receiving source may already have opened. Mark this work retrospective.')
    historic=json.loads((donor/'results.json').read_text());store={}
    field=checked(original/'forecasts.npz','3a7b39ed8dddd75555e65f8ff671e3472169afb04764760d49134b3ca4e2d7fe')
    with np.load(field) as f:ids,names,pred=f['ids'],f['names'],f['values']
    if names[0]!='candidate' or pred.shape!=(1024,175):raise ValueError('Different source field')
    paths={'historical/forecasts.npz':field,'historical/source_issue.json':original/'issued.json','historical/receiving_cohorts.json':primary/'cohorts.json',
           'historical/donor_results.json':donor/'results.json','historical/f132_source_protection.json':primary/'source_restore.json',
           'repo/registration.md':protocol,'repo/issue.py':Path(__file__),'repo/source_rule.py':repo/'scripts/repeat_turnover_16h_residual_transfer.py','repo/test.py':repo/'tests/test_repeat_turnover_fibroblast134.py'}
    for site in ('boston','colorado'):
        file=checked(donor/'outcomes'/(site+'.npz'),historic['sources'][site]['target'])
        paths['historical/'+site+'.npz']=file;paths['historical/'+site+'.json']=file.with_suffix('.json')
        with np.load(file) as s:
            idx={gene:i for i,gene in enumerate(s['ids'])};store[site]=s['old_fraction'][[idx[g] for g in ids]]
    for file in (original/'originals/public').glob('*.json'):paths['historical/originals/'+file.name]=file
    program='import warnings,sys,io\nimport numpy as np\n'+inspect.getsource(measured_donors)+inspect.getsource(forecasts)+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
 target,available=measured_donors(b['boston'],b['colorado'])
 source=b['names'].tolist()
 # The previously frozen source rule calls its nominated input matched/nominee.
 # Restore the actual receiving method label when writing this experiment.
 source[0]='matched/nominee'
 names,values=forecasts(source,b['values'],target)
 names=[n[:-len('matched/nominee')]+'candidate' if n.endswith('/matched/nominee') else n for n in names]
 out=io.BytesIO();np.savez_compressed(out,ids=b['ids'],names=np.array(names),values=values,donor_coverage=available,donor_fraction=target[:,0]);sys.stdout.buffer.write(out.getvalue())
"""
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    raw=remote(adapter,program,'issue',stream_packet(ids=ids,names=names,values=pred,**store))
    with np.load(io.BytesIO(raw)) as out:
        np.testing.assert_equal(out['ids'],ids)
        if out['values'].shape!=(1024,1052) or len(set(out['names']))!=1052 or out['names'][0]!='candidate':raise ValueError('Different corrected field')
        measured=out['donor_coverage'];coverage=dict(boston=int(sum(measured[:,0])),colorado=int(sum(measured[:,1])),both=int(measured.all(1).sum()),neither=int((~measured.any(1)).sum()))
    target=root/'forecasts.npz';target.write_bytes(raw)
    save_json(root/'issued.json',dict(forecasts=digest(target),prior_field=digest(field),protocol=digest(protocol),program=__import__('hashlib').sha256(program.encode()).hexdigest(),
                                      donor_sources=historic['sources'],coverage=coverage,received_labels=0,methods=1052,genes=1024))
    paths.update({'study/forecasts.npz':target,'study/issued.json':root/'issued.json'})
    meta=protect(root,backup,'issue',paths)
    meta['before_primary_release']=not any((primary/n).exists() for n in ('issue_restore.json','remote','outcomes'))
    save_json(root/'issue_restore.json',meta)
    if not meta['before_primary_release']:raise ValueError('The receiving release overlapped archive protection. This comparison is retrospective.')


if __name__=='__main__':issue(*(Path(p).resolve() for p in sys.argv[1:4]))
