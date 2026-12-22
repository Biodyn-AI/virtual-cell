"""Cold-restore the protein identifier audit, its physical measurements and its historical forecasts."""
import json
from pathlib import Path
import sys
import tempfile


def preserve_inputs(analyses,backup,repo):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,digest,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve

    post=analyses/'2026-12-07-repeat-tabdpt-gpu/post_reboot'
    stage=post/'protein_accession_audit';historical=analyses/'2026-12-08-historical-arrested-rate-public'
    original=post/'historical_protein_development_recovery.json'
    verify_signed_receipt(Path(json.loads(original.read_text())['snapshot']),signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    report=json.loads((stage/'report.json').read_text())
    extra=json.loads((stage/'stable_identifier_extension/report.json').read_text())
    for path,expected in [(stage/'human_reviewed.dat.gz',report['archive_sha256']),
                          (stage/'human_unreviewed_loci.tsv.gz',extra['unreviewed_archive_sha256']),
                          (stage/'annotated_rows.json',report['mapping_sha256']),
                          (stage/'human_rates_curated.npz',report['rate_sha256']),
                          (stage/'stable_identifier_extension/linked_unreviewed.json',extra['linked_accessions_sha256'])]:
        if digest(path)!=expected:raise ValueError('Changed protein identifiers: '+str(path))
    files={'prior/recovery.json':original}
    for folder,prefix in [(stage,'annotation'),(historical/'packets','historical/packets'),(historical/'originals','historical/originals'),
                          (historical/'repro','historical/repro'),(post/'protein_rate_identity','historical/matched_rate')]:
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in ('.npz','.gz','.txt','.json','.py'):
                files[prefix+'/'+str(path.relative_to(folder))]=path
    files['historical/registration.md']=historical/'registration.md'
    for n in ('repeat_turnover_accession_audit','repeat_turnover_curated_sensitivity','repeat_turnover_arrested_historical_public',
              'repeat_turnover_rate_identity','repeat_turnover_accession_recovery','repeat_turnover_arrested104_inputs',
              'repeat_turnover_arrested104_release','repeat_turnover_arrested104_comparators','repeat_turnover_change_originals'):
        files['repository/scripts/'+n+'.py']=repo/'scripts'/(n+'.py')
    for n in ('repeat_turnover_accession_audit','repeat_turnover_rate_identity'):
        files['repository/tests/test_'+n+'.py']=repo/'tests'/('test_'+n+'.py')
    for n in ('repeat_turnover_accession_audit','repeat_turnover_arrested_historical_public','repeat_turnover_arrested_rate_results'):
        files['repository/docs/'+n+'.md']=repo/'docs'/(n+'.md')
    for n in ('repeat_turnover_accession_audit','repeat_turnover_accession_links','repeat_turnover_curated_sensitivity',
              'repeat_turnover_curated_uncertainty','repeat_turnover_rate_identity'):
        files['repository/results/'+n+'.json']=repo/'results'/(n+'.json')
    for rule in ('complete','supported','isoforms'):
        if not (stage/'sensitivity'/rule/'paired/uncertainty.json').is_file():raise ValueError('Incomplete paired uncertainties')
    issued=json.loads((historical/'originals/source_packets.json').read_text())
    if len(issued['cases'])!=18 or len(issued['engines'])!=5:raise ValueError('Incomplete historical equal-input field')
    for label,expected in issued['cases'].items():
        if digest(historical/'packets'/(label+'.npz'))!=expected:raise ValueError('Changed historical comparison input')
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        tree=Path(tmp)/'protein_id_audit';tree.mkdir();records={}
        for name,path in sorted(files.items()):
            target=tree/name;target.parent.mkdir(parents=True,exist_ok=True)
            clone_or_copy(path,target);records[name]=digest(path)
        manifest=tree/'release.sha256';manifest.write_text(''.join(f'{v}  {n}\n' for n,v in records.items()))
        checksum=digest(manifest);destination=backup/'published_release_copies'/('protein_id_audit_'+checksum[:12])
        preserve(tree,destination,checksum,len(records),backup,manifest.name)
    verify_signed_receipt(destination,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for name,value in {**records,'release.sha256':checksum}.items():
        if digest(destination/'data'/name)!=value:raise ValueError('Cold restoration failed for '+name)
    result=dict(files=len(records),bytes=sum(p.stat().st_size for p in files.values()),release=checksum,snapshot=str(destination))
    (post/'protein_accession_recovery.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':print(preserve_inputs(*(Path(p).resolve() for p in sys.argv[1:4])))
