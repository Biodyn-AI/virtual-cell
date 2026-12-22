"""Preserve population-aware distributions for the previously unopened p21 recordings."""
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from subprocess import CalledProcessError

import numpy as np
from repeat_p21_population_transport_review import remote_model
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability109_originals import GROUPS
from repeat_p21_probability_review import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def run(studies,backup,repo):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53'
    stage=root/'p21_probability109';area=stage/'population';area.mkdir(exist_ok=True)
    source=root/'p21_probability_new_sources'
    design=repo/'docs/repeat_p21_probability109_population_control.md';model=repo/'scripts/repeat_p21_population_transport.py'
    development=json.loads((root/'p21_population_transport_development/issued.json').read_text())
    checked(model,development['model']);worker=remote_model(model)
    registration=json.loads((stage/'public_inputs.json').read_text())
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    traces={};files={};reports={}
    for g in GROUPS:
        early=checked(source/(g+'_early.npz'),registration['groups'][g]['source'])
        with np.load(early) as b:ids=b['ids'];packet=stream_packet(ids=ids,early=b['early'])
        dest=area/(g+'.npz');side=dest.with_suffix('.json')
        if not side.is_file():
            if (stage/'outcomes').exists():raise RuntimeError('Fresh outcomes already disclosed before supplemental issuance')
            for n in range(4):
                try:raw=remote(adapter,worker,'issue',packet);break
                except CalledProcessError:
                    if n==3:raise
                    time.sleep(20*(n+1))
            with np.load(io.BytesIO(raw)) as b:
                np.testing.assert_equal(b['ids'],ids)
                if b['forecasts'].shape!=(len(ids),21,9) or not np.isfinite(b['forecasts']).all():raise ValueError('Different population comparison')
                save_npz(dest,{k:b[k] for k in b.files})
            save_json(side,dict(input=digest(early),model=digest(model),spec=digest(design),output=digest(dest),rows=len(ids),methods=21))
        r=json.loads(side.read_text())
        if (r['input'],r['model'],r['spec'],r['output'],r['rows'])!=(digest(early),digest(model),digest(design),digest(dest),len(ids)):
            raise ValueError('Changed scientific input or projection')
        reports[g]=r;files['banks/'+dest.name]=dest;files['banks/'+side.name]=side;files['early/'+early.name]=early
    for p in (model,design,Path(__file__),repo/'scripts/repeat_p21_population_transport_review.py',
              repo/'scripts/repeat_p21_probability109.py',repo/'scripts/repeat_p21_published_hill.py',
              repo/'scripts/repeat_p53_feedback.py',repo/'scripts/repeat_p21_probability109_issue.py',
              repo/'tests/test_repeat_p21_population_transport.py',repo/'docs/repeat_p21_population_transport_development.md',
              repo/'results/repeat_p21_population_transport_summary.json'):
        files['repo/'+str(p.resolve().relative_to(repo))]=p
    for p in (root/'p21_population_transport_development').glob('*'):
        if p.suffix in ('.npz','.json'):files['development/'+p.name]=p
    if (stage/'outcomes').exists():raise RuntimeError('Fresh outcomes disclosed before supplemental seal')
    spec=area/'issued.json';save_json(spec,dict(groups=reports,spec=digest(design),source=digest(model),receiving_outcomes_opened=0))
    files['banks/issued.json']=spec
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        snapshot=Path(tmp)/'snapshot';snapshot.mkdir()
        for name,path in sorted(files.items()):
            dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True);clone_or_copy(path,dest);traces[name]=digest(path)
        inventory=snapshot/'release.sha256';inventory.write_text(''.join(f'{v}  {n}\n' for n,v in traces.items()))
        checksum=digest(inventory);dest=backup/'published_release_copies'/('p21_f109_population_'+checksum[:12])
        preserve(snapshot,dest,checksum,len(traces),backup,inventory.name)
    verify_signed_receipt(dest,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for name,val in {**traces,'release.sha256':checksum}.items():checked(dest/'data'/name,val)
    save_json(area/'verified.json',dict(release=checksum,snapshot=str(dest),files=len(files),issued=digest(spec),rows=sum(r['rows'] for r in reports.values())))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
