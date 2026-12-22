"""Protect historical protein inputs and both sites' issued atlas forecasts on external storage."""
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from repeat_p21_probability109_issue import checked
from repeat_turnover_16h_atlas115_issue import ENGINES
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def recover(studies,backup,repo,mode):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    root=studies/'2026-12-08-repeat-protein-16h-transfer';area=root/'originals'
    qualification=studies/'2026-12-07-repeat-turnover-prospects/historic_source_qualification'
    physical=qualification/'colorado_splat';history=json.loads((root/'atlas.json').read_text())
    selected=json.loads((root/'conventional.json').read_text())
    files={};read=lambda p:json.loads(p.read_text())
    for name in ['registration.md','colorado_receiving_registry.json','atlas.json','atlas.npz','source_excluded_symbols.json',
                 'munich_measured16.npz','munich_measured16.json','conventional.npz','conventional.json','dispatch.py','acquire_sources.py',
                 'direct_conventional.npz','direct_conventional.json','residual_conventional.npz','residual_conventional.json']:
        files['study/'+name]=root/name
    for p in [*repo.glob('scripts/repeat_turnover_16h_atlas115*.py'),*repo.glob('tests/test_repeat_turnover_16h_atlas115*.py'),
              repo/'docs/repeat_turnover_16h_atlas115_plan.md',repo/'docs/repeat_turnover_16h_atlas115_culture_inference.md']:
        files['repo/'+str(p.relative_to(repo))]=p
    for p in (root/'repro').glob('*.py'):files['model/'+p.name]=p
    for name in ('repeat_turnover_data.py','repeat_turnover_timed.py','repeat_turnover_multichemistry.py','repeat_turnover_boston_early.py',
                 'repeat_turnover_raw_channels.py','repeat_turnover_accession_audit.py','repeat_turnover_sparse_source.py',
                 'repeat_turnover_external_data.py','repeat_turnover_change_originals.py','repeat_p21_probability_review.py','repeat_p21_probability109_issue.py'):
        files['repo/scripts/'+name]=repo/'scripts'/name
    for p in (qualification/'PXD005857_header.json',qualification/'PXD005857_mqpar.xml',
              qualification/'PXD005857_proteingroups.txt',qualification/'boston_early/source.json',qualification/'boston_early/verified.json'):
        files['boston/'+str(p.relative_to(qualification))]=p
    for p in [physical/'paper.xml',physical/'basis_file_metadata.json',physical/'figshare_official.json',*physical.glob('JPST*_proxi.json'),
              *physical.glob('JPST*.txt'),*physical.glob('PXD*.px.xml'),*physical.glob('*xlsx_headers.json')]:
        files['colorado_metadata/'+p.name]=p
    for name,h in history['sources'].items():
        p=checked(Path(name),h);files['historical/'+str(p.relative_to(studies))]=p
    files['study/originals/source_packets.json']=area/'source_packets.json'
    for k,h in selected['sources'].items():
        p=checked(area/(k+'_packet.npz'),h);files['study/originals/'+p.name]=p
        files['study/originals/'+p.with_suffix('.json').name]=p.with_suffix('.json')
    if mode=='issue':
        source_proof=read(root/'source_restore.json')
        source_snapshot=Path(source_proof['snapshot'])
        verify_signed_receipt(source_snapshot,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
        initial=checked(source_snapshot/'data/release.sha256',source_proof['release'])
        for line in initial.read_text().splitlines():
            expected,name=line.split('  ',1)
            if name.startswith('study/'):
                checked(root/Path(name).relative_to('study'),expected)
                checked(source_snapshot/'data'/name,expected)
        files['study/source_restore.json']=root/'source_restore.json'
        files['study/dispatch_released_diagnostic.py']=root/'dispatch_released_diagnostic.py'
        files['study/originals/diagnostic_handoff.json']=area/'diagnostic_handoff.json'
        if (root/'runpod_cpu/verified.json').is_file():
            native=read(root/'runpod_cpu/verified.json')
            checked(root/'runpod_cpu/residual_kumo_medium.npz',native['residual'])
            for name in ('verified.json','direct_comparison.json','direct1_resources.json','residual1_resources.json',
                         'residual2_resources.json','inputs.tgz','run_original.py','direct_kumo_medium.npz',
                         'direct_kumo_medium.json','independent_first.npz','independent_first.json'):
                files['study/runpod_cpu/'+name]=root/'runpod_cpu'/name
            for rel in ('scripts/repeat_turnover_16h_runpod.py','tests/test_repeat_turnover_16h_runpod.py'):
                files['repo/'+rel]=repo/rel
        while not all((area/'public'/(r+'_'+e+'.json')).is_file() for e in ENGINES for r in ('direct','residual')):time.sleep(20)
        while not (root/'gene_identifiers.json').is_file():time.sleep(10)
        files['study/gene_identifiers.json']=root/'gene_identifiers.json'
        ident=read(root/'gene_identifiers.json')['sources']
        lineage=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/protein_accession_audit'
        for name,key in [('human_reviewed.dat.gz','reviewed'),('human_unreviewed_loci.tsv.gz','unreviewed')]:
            files['annotations/'+name]=checked(lineage/name,ident[key])
        if (root/'outcomes').exists():raise ValueError('Target values disclosed before the complete protection')
        with np.load(checked(root/'conventional.npz',selected['conventional'])) as c:
            ids=c['ids'];primary=c['primary'];names=c['names'].tolist();base=c['values'][primary]
        whole={n:base[:,i] for i,n in enumerate(names)}
        for e in ENGINES:
            for role in ('direct','residual'):
                p=area/'public'/(role+'_'+e+'.npz');r=read(p.with_suffix('.json'))
                if r['packet']!=selected['sources'][role] or r['held_outcomes_read']!=0:raise ValueError('Different frozen model case')
                checked(p,r['output'])
                with np.load(p) as b:
                    np.testing.assert_equal(b['ids'],ids[primary]);assert b['values'].shape==(len(primary),2)
                    for i,n in enumerate(b['names']):whole['public/'+role+'/'+n]=np.clip(b['values'][:,i]+(whole['nominee'] if role=='residual' else 0),0,1)
                for file in (p,p.with_suffix('.json')):files['study/originals/public/'+file.name]=file
        combined=root/'primary.npz';save_npz(combined,dict(ids=ids[primary],names=np.array(list(whole)),values=np.column_stack(list(whole.values()))))
        if len(whole)!=44 or len(primary)!=1024 or not np.isfinite(np.column_stack(list(whole.values()))).all():
            raise ValueError('Missing predeclared primary field')
        files['study/primary.npz']=combined
        for p in (root/'riana_qualification').glob('*'):
            if p.is_file() and p.suffix in ('.json','.gz'):files['study/riana/'+p.name]=p
        for p in (repo/'scripts/repeat_turnover_16h_riana.py',repo/'tests/test_repeat_turnover_16h_riana.py',repo/'docs/repeat_turnover_16h_riana_qualification.md'):
            files['repo/'+str(p.relative_to(repo))]=p
    elif mode=='result':
        from repeat_turnover_16h_atlas115_receivers import verify_issue
        _,proof=verify_issue(studies,backup)
        # Preserve the physical-pooling cross-check and the separately dated
        # development experiment alongside the original prospective readout.
        for directory in ('runpod_cpu/native_pool','runpod_cpu/statistics','rank_marginal'):
            for record in (root/directory).glob('*'):
                if record.is_file() and not record.is_symlink() and record.suffix in ('.npz','.json'):
                    files['study/'+str(record.relative_to(root))]=record
        for rel in ('scripts/repeat_turnover_16h_runpod_pool.py','scripts/repeat_turnover_16h_runpod_scores.py',
                    'scripts/repeat_turnover_16h_runpod_reviews.py','scripts/repeat_turnover_16h_marginal.py',
                    'tests/test_repeat_turnover_16h_marginal.py','docs/repeat_turnover_16h_marginal_plan.md',
                    'docs/repeat_turnover_16h_atlas115_results.md'):
            files['repo/'+rel]=repo/rel
        for lane in ('colorado','colorado_extra'):
            parity=root/'runpod_cpu'/lane/'parity.json'
            if parity.is_file():
                pilot=read(parity)
                if (pilot['native']['output']!=pilot['runpod']['output'] or
                    pilot['runpod']['issue']!=proof['release']):
                    raise ValueError('Different native Colorado protein pilot')
                files['study/runpod_cpu/'+lane+'/parity.json']=parity
                for name in ('scripts/repeat_turnover_16h_runpod_measure.py','tests/test_repeat_turnover_16h_runpod_measure.py'):
                    files['repo/'+name]=repo/name
        from repeat_turnover_16h_ordering_score import run as score_ordering
        if not (root/'ordering/results.json').is_file():score_ordering(studies,backup,repo)
        for name in ('verified.json','results.json'):files['study/ordering/'+name]=root/'ordering'/name
        for rel in ('scripts/repeat_turnover_16h_ordering_score.py','results/repeat_turnover_16h_ordering_external.json',
                    'docs/repeat_turnover_16h_ordering_development.md','docs/repeat_turnover_16h_division_evidence.md'):
            files['repo/'+rel]=repo/rel
        files['study/issue_restore.json']=root/'issue_restore.json'
        files['study/physical_restore.json']=root/'physical_restore.json'
        files['study/physical_release.sha256']=root/'physical_release.sha256'
        files['study/results.json']=root/'results.json'
        files['study/riana/results.json']=root/'riana_qualification/results.json'
        files['repo/results/repeat_turnover_16h_riana_summary.json']=repo/'results/repeat_turnover_16h_riana_summary.json'
        files['study/source_scale/verified.json']=root/'source_scale/verified.json'
        files['study/source_scale/results.json']=root/'source_scale/results.json'
        files['repo/results/repeat_turnover_16h_source_scale_external_summary.json']=repo/'results/repeat_turnover_16h_source_scale_external_summary.json'
        files['repo/scripts/repeat_turnover_16h_source_scale_score.py']=repo/'scripts/repeat_turnover_16h_source_scale_score.py'
        files['study/gene_identifiers.json']=root/'gene_identifiers.json'
        files['repo/results/repeat_turnover_16h_atlas115_summary.json']=repo/'results/repeat_turnover_16h_atlas115_summary.json'
        for p in (root/'outcomes').rglob('*'):
            if p.is_file():files['study/'+str(p.relative_to(root))]=p
        held=read(root/'results.json')
        if held['issue']!=proof['release'] or set(held['sites'])!={'boston','colorado'}:
            raise ValueError('Unbound two-lab readout')
        for site in held['sites']:
            p=root/'outcomes'/(site+'.npz');checked(p,held['sources'][site]['target'])
        for r in read(root/'colorado_receiving_registry.json')['files']:
            src=root/'physical'/r['culture']/r['name'];side=src.with_name(src.name+'.sha256')
            checked(src,side.read_text().strip())
            for p in (src,side):files['study/'+str(p.relative_to(root))]=p
    elif mode!='source':raise ValueError('Unknown protection stage')
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        prep=Path(tmp)/'snapshot';prep.mkdir();hashes={}
        for name,p in sorted(files.items()):
            dest=prep/name;dest.parent.mkdir(parents=True,exist_ok=True);clone_or_copy(p,dest);hashes[name]=digest(p)
        inventory=prep/'release.sha256';inventory.write_text(''.join(f'{v}  {n}\n' for n,v in hashes.items()))
        checksum=digest(inventory);dest=backup/'published_release_copies'/('protein_f115_'+mode+'_'+checksum[:12])
        preserve(prep,dest,checksum,len(hashes),backup,inventory.name)
    verify_signed_receipt(dest,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for name,h in {**hashes,'release.sha256':checksum}.items():checked(dest/'data'/name,h)
    proof=dict(release=checksum,snapshot=str(dest),files=len(files),bytes=sum(p.stat().st_size for p in files.values()),
        registered=history['registered'],stage=mode,receiving_outcomes=(2 if mode=='result' else 0))
    save_json(root/(mode+'_restore.json'),proof);print(json.dumps(proof))


if __name__=='__main__':recover(*(Path(p).resolve() for p in sys.argv[2:5]),mode=sys.argv[1])
