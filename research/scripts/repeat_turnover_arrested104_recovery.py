"""Verify and cold-restore the prospective two-lab arrested-cell protein study at each release."""
import json
from pathlib import Path
import sys
import tempfile


def preserve_trial(study,post,backup,repo,mode):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,digest,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve

    if mode not in ('source','numerical','results'):raise ValueError(mode)
    previous=study.parent/'2026-12-07-repeat-turnover-cambridge-nagoya'
    if mode!='results' and any((previous/(s+'_truth.npz')).exists() for s in ('cambridge','nagoya')):
        raise ValueError('Cannot backdate a prospective release')
    paths={}
    def add(prefix,root,relative,expected=None):
        p=root/relative
        if not p.is_file() or (expected is not None and digest(p)!=expected):raise ValueError('Incomplete source '+str(p))
        paths[prefix+'/'+str(relative)]=p
    inputs=json.loads((study/'source_issuance.json').read_text())
    for n in ('registration.md','source_issuance.json','shared_outcome_gate.json','dispatch_registered.py','originals/source_packets.json'):
        add('study',study,n)
    prior=post/'historical_protein_development_recovery.json';hist=json.loads(prior.read_text())
    verify_signed_receipt(Path(hist['snapshot']),signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    add('earlier',post,prior.name); add('external',post/'protein_arrested_rate_development','human_rates.npz',inputs['external'])
    add('external',post/'protein_arrested_rate_development','mapped_rows.json',inputs['external_mapping'])
    add('physical',previous,'complexes.json');add('physical',previous,'source_registration.json')
    for n in ('scientific_step.py','release_registered_studies.py'):
        add('shared-outcome-guard',post/'paired_protein_originals',n)
    for site,spec in inputs['sites'].items():
        add('physical',previous,site+'_local.npz')
        add('physical',previous,'models/'+site+'_features.npz',spec['original_features'])
        for folder in ('three','seven','extended'):
            for path in (study/folder).glob(site+'_*'):
                if path.suffix in ('.npz','.json'):add('study',study,path.relative_to(study))
        for design,case in spec['cases'].items():
            add('study',study,'packets/'+site+'_'+design+'.npz',case['packet'])
            add('study',study,'originals/'+site+'_'+design+'_packet.json')
    for folder in ('prior_field','repro'):
        for path in (study/folder).rglob('*'):
            if path.is_file() and path.suffix in ('.py','.npz','.json'):add('study',study,path.relative_to(study))
    for n in ('repeat_turnover_arrested104_inputs.py','repeat_turnover_arrested104_comparators.py',
              'repeat_turnover_arrested104_release.py','repeat_turnover_arrested104_recovery.py','repeat_turnover_change_originals.py',
              'repeat_turnover_arrested_rate.py','repeat_turnover_source_stack.py','repeat_turnover_source_stack_review.py',
              'repeat_turnover_conditional_review.py','repeat_turnover_multichemistry_score.py','repeat_peptide_turnover_transfer_score.py'):
        add('repository',repo,'scripts/'+n)
    for n in ('test_repeat_turnover_arrested104_inputs.py','test_repeat_turnover_arrested104_release.py','test_repeat_turnover_arrested_rate.py'):
        add('repository',repo,'tests/'+n)
    if mode in ('numerical','results'):
        add('study',study,'numerical_release.json');add('study',study,'source_recovery.json')
        numerical=json.loads((study/'numerical_release.json').read_text())
        for n,h in numerical['sources'].items():add('study',study,n,h)
        for s,v in numerical['sites'].items():add('study',study,s+'_issued.npz',v['bank'])
        for folder in ('originals/footprint','originals/raw_tabdpt'):
            for p in (study/folder).rglob('*'):
                if p.suffix in ('.npz','.json'):add('study',study,p.relative_to(study))
    if mode=='results':
        add('study',study,'numerical_recovery.json');add('study',study,'scores.json')
        for path in (study/'scored_parts').glob('*.json'):add('study',study,path.relative_to(study))
        for site in ('cambridge','nagoya'):
            add('physical',previous,site+'_truth.npz');add('physical',previous,site+'_truth.json')
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        stage=Path(tmp)/('f104_'+mode);stage.mkdir();records={}
        for n,p in sorted(paths.items()):
            target=stage/n;target.parent.mkdir(parents=True,exist_ok=True);clone_or_copy(p,target);records[n]=digest(p)
        mf=stage/'release.sha256';mf.write_text(''.join(f'{v}  {n}\n' for n,v in records.items()))
        checksum=digest(mf);destination=backup/'published_release_copies'/(stage.name+'_'+checksum[:12])
        preserve(stage,destination,checksum,len(records),backup,mf.name)
    verify_signed_receipt(destination,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    if digest(destination/'data/release.sha256')!=checksum:raise ValueError('The restored signed manifest differs')
    for name,value in records.items():
        if digest(destination/'data'/name)!=value:raise ValueError('The restored numerical data differ')
    report=dict(family=104,stage=mode,release=checksum,snapshot=str(destination),files=len(records),bytes=sum(p.stat().st_size for p in paths.values()))
    (study/(mode+'_recovery.json')).write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    print(preserve_trial(*(Path(s).resolve() for s in sys.argv[2:6]),sys.argv[1]))
