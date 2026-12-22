"""Verify and restore the development forecasts with their immutable input releases."""
import json
from pathlib import Path
import sys
import tempfile

from repeat_p21_probability109_issue import checked
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def recover(studies, backup, repo):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy, signer_fingerprint, verify_signed_receipt
    from preserve_published_manifest import preserve
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53'
    stage=root/'p21_probability109'
    area=root/'p21_rank_kinetics_development'
    final=json.loads((area/'results.json').read_text())
    reviewed=repo/'results/repeat_p21_rank_kinetics_development.json'
    checked(reviewed,digest(area/'results.json'))
    checked(area/'historical_fit.npz',final['fit'])
    issued=json.loads((area/'forecast_files.json').read_text())
    checked(reviewed,issued['scores'])
    files={'fit.npz':area/'historical_fit.npz','results.json':reviewed,'forecast_files.json':area/'forecast_files.json'}
    for key,h in issued['forecasts'].items():
        file=checked(area/(key.replace('/','_')+'_predictions.npz'),h)
        files['forecasts/'+file.name]=file
    if len(issued['forecasts'])!=8:raise ValueError('Missing forecast cohort')
    public_key=signer_fingerprint(backup/'signing/recovery_ed25519.pub')
    for key,p in [('issuance',stage/'issue_restore.json'),('population',stage/'population/verified.json'),('outcomes',stage/'result_restore.json')]:
        r=json.loads(p.read_text());snap=Path(r['snapshot']);verify_signed_receipt(snap,public_key)
        checked(snap/'data/release.sha256',r.get('release') or r['sha256'])
        files['references/'+key+'.json']=p
    for rel in ('scripts/repeat_p21_rank_kinetics.py','scripts/repeat_p21_rank_kinetics_recovery.py',
                'tests/test_repeat_p21_rank_kinetics.py','docs/repeat_p21_rank_kinetics_development.md',
                'docs/repeat_p21_rank_kinetics_results.md'):
        files[rel]=repo/rel
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        work=Path(tmp);hashes={}
        for name,path in files.items():
            dst=work/name;dst.parent.mkdir(parents=True,exist_ok=True)
            clone_or_copy(path,dst);hashes[name]=digest(path)
        manifest=work/'release.sha256';manifest.write_text(''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
        sha=digest(manifest);dest=backup/'published_release_copies'/('p21_rank_kinetics_'+sha[:12])
        preserve(work,dest,sha,len(hashes),backup,manifest.name)
    verify_signed_receipt(dest,public_key)
    for key,h in {**hashes,manifest.name:sha}.items():checked(dest/'data'/key,h)
    save_json(area/'verified.json',dict(release=sha,snapshot=str(dest),files=len(files),development=True))


if __name__=='__main__':recover(*(Path(p).resolve() for p in sys.argv[1:4]))
