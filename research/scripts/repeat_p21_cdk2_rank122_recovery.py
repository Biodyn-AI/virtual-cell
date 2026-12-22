"""Cold-recover the eligible cells, complete forecasts or outcomes for family 122."""
import json
from pathlib import Path
import sys
import tempfile

from repeat_p21_probability109_issue import checked
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def verify(folder,stage):
    backup=folder.parents[3]/'backups/2026-12-06-repeat-study'
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint,verify_signed_receipt
    expected=json.loads((folder/(stage+'_restore.json')).read_text())
    snap=Path(expected['snapshot'])
    verify_signed_receipt(snap,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    manifest=checked(snap/'data/release.sha256',expected['release'])
    for line in manifest.read_text().splitlines():
        h,name=line.split('  ',1)
        checked(snap/'data'/name,h)
        if name.startswith('study/'):
            checked(folder/name.removeprefix('study/'),h)
    return expected


def recover(folder,repo,stage):
    backup=folder.parents[3]/'backups/2026-12-06-repeat-study'
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy
    from preserve_published_manifest import preserve
    from repeat_p21_cdk2_rank122_sources import FIELDS
    source=folder.parent/'p21_cdk2_source_qualification'
    files={'study/'+n:folder/n for n in ('registration.md','area_clock.md','roster.json')}
    for p in (source/'london_fixed_fig4d').iterdir():
        if p.is_file():files['london/'+p.name]=p
    for n in ('boulder_map_Fig_3_5.partial','boulder_map_manifest.json','boulder_map_info.json',
              'rff_c82d181c-6b8e-44f5-b747-7601693063bf.json'):
        files['deposits/'+n]=source/n
    curves=folder.parent/'cross_sectional_87/native.npz'
    proof=folder.parent/'cross_sectional_87/chapel_hill_model.json'
    checked(curves,json.loads(proof.read_text())['native'])
    files.update({'model/barr.npz':curves,'model/barr_source.json':proof})
    for p in [*repo.glob('scripts/repeat_p21_cdk2_rank122*.py'),*repo.glob('tests/test_repeat_p21_cdk2_rank122*.py'),
              *repo.glob('docs/repeat_p21_cdk2_rank122*.md')]:
        files[str(p.relative_to(repo))]=p
    for n in ('repeat_erk_baltimore_layout.py','repeat_p21_cambridge_nuclei.py','repeat_p21_phase_occupancy.py',
              'repeat_p21_adaptive_rank.py','repeat_turnover_sparse_source.py','repeat_turnover_external_data.py'):
        files['scripts/'+n]=repo/'scripts'/n
    records=json.loads((folder/'roster.json').read_text())
    for site,field in FIELDS:
        group=site+'_'+field
        path=folder/'roster'/(group+'.npz');checked(path,records['groups'][group]['sha256'])
        files['study/roster/'+path.name]=path
    if stage not in ('roster','issue','result'):raise ValueError('Unknown preservation stage')
    if stage in ('issue','result'):
        verify(folder,'roster')
        if stage=='issue':
            from repeat_p21_cdk2_rank122_issue import collect
            collect(folder)
        for name in ('calibration.json','issued.json','roster_restore.json','dependencies.tar','source_packets.tar'):
            files['study/'+name]=folder/name
        for name in ('repeat_kumo_regression.py','repeat_tabicl_regression.py'):
            files['scripts/'+name]=repo/'scripts'/name
        for name in ('packets','calibration','conventional','public','raw_public','predictions'):
            for p in (folder/name).rglob('*'):
                if p.is_file():files['study/'+str(p.relative_to(folder))]=p
    if stage=='result':
        verify(folder,'issue')
        diagnostic=folder/'mechanistic_weight_diagnosis.json'
        if diagnostic.is_file():
            if json.loads(diagnostic.read_text())['issue']!=json.loads((folder/'issue_restore.json').read_text())['release']:
                raise ValueError('Different source of the ensemble diagnostic')
            files['study/'+diagnostic.name]=diagnostic
        summary=repo/'results/repeat_p21_cdk2_rank122_summary.json'
        if json.loads(summary.read_text())['all_results']!=digest(folder/'results.json'):
            raise ValueError('Different science summary')
        files['results/'+summary.name]=summary
        for name in ('issue_restore.json','evaluation.json','results.json'):
            files['study/'+name]=folder/name
        for p in (folder/'evaluation').glob('*.npz'):
            files['study/evaluation/'+p.name]=p
        for p in (folder/'scores').glob('*.json'):
            files['study/scores/'+p.name]=p
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        snapshot=Path(tmp)/'snapshot';snapshot.mkdir();hashes={}
        for name,path in sorted(files.items()):
            target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True)
            clone_or_copy(path,target);hashes[name]=digest(path)
        manifest=snapshot/'release.sha256'
        manifest.write_text(''.join(f'{h}  {n}\n' for n,h in hashes.items()))
        checksum=digest(manifest)
        dest=backup/'published_release_copies'/('p21_f122_'+stage+'_'+checksum[:12])
        preserve(snapshot,dest,checksum,len(hashes),backup,manifest.name)
    save_json(folder/(stage+'_restore.json'),dict(release=checksum,snapshot=str(dest),files=len(files),stage=stage))
    return verify(folder,stage)


if __name__=='__main__':print(recover(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve(),sys.argv[1]))
