"""Cold-restore the historical model development, physical inputs and mathematical certificates."""
import json
from pathlib import Path
import sys
import tempfile


def preserve_development(study, post, backup, repo):
    sys.path.insert(0, str(backup))
    from create_recovery import clone_or_copy, digest, signer_fingerprint, verify_signed_receipt
    from preserve_published_manifest import preserve

    folders = {
        'protein_conditional_development': ('development.json','uncertainty.json'),
        'protein_source_stack_development': ('development.json','uncertainty.json'),
        'protein_convex_bounds': ('bounds.json',),
        'protein_shared_frontier': ('comparison.json','uncertainty.json'),
        'protein_disjoint_donor': ('comparison.json','uncertainty.json'),
        'protein_arrested_rate_development': ('comparison.json','uncertainty.json','mapped_rows.json','human_rates.json'),
    }
    files = {}
    def add(prefix, path, expected=None):
        if not path.is_file() or (expected is not None and digest(path) != expected):
            raise ValueError(f'Incomplete or changed scientific source {path}')
        files[prefix] = path
    for folder, mandatory in folders.items():
        for name in mandatory:
            add(f'development/{folder}/{name}', post/folder/name)
        for path in (post/folder).iterdir():
            if path.suffix in {'.json','.npz'}:
                add(f'development/{folder}/{path.name}', path)
    release = json.loads((study/'release.json').read_text())
    provenance = json.loads((study/'model_provenance.json').read_text())
    historical = json.loads((study/'scores.json').read_text())
    for name in ('release.json', 'scores.json'):
        add('original/'+name, study/name)
    for name, expected in {**release['sha256'], **provenance['local_files']}.items():
        add('original/'+name, study/name, expected)
    for name, expected in provenance['input_files_relative_to_analyses'].items():
        if name.startswith('2026-12-07-repeat-turnover'):
            add('analyses/'+name, study.parent/name, expected)
    for site, report in historical['sites'].items():
        name = site+'_truth.npz'
        add('original/'+name, study/name, report['truth_sha256'])
    outside=study.parent/'2026-12-07-repeat-turnover-prospects/historic_source_qualification'
    reference=study.parent/'2026-12-07-repeat-turnover-babraham/source'
    public=json.loads((post/'protein_arrested_rate_development/human_rates.json').read_text())
    for filename,expected in [('german_hela_1_pr101183k_si_002.xls',public['source']),
                              ('german_hela_1_supplement.json',public['metadata'])]:
        add('independent-source/'+filename,outside/filename,expected)
    for path in (outside/'runtime').glob('xlrd-*.whl'):
        add('independent-source/runtime/'+path.name,path)
    add('independent-source/UP000005640_reviewed.fasta',reference/'UP000005640_reviewed.fasta',public['fasta'])
    add('independent-source/UP000005640_reviewed.json',reference/'UP000005640_reviewed.json')
    sources = [
        'scripts/repeat_turnover_conditional_weights.py', 'scripts/repeat_turnover_conditional_review.py',
        'scripts/repeat_turnover_source_stack.py', 'scripts/repeat_turnover_source_stack_review.py',
        'scripts/repeat_turnover_development_intervals.py', 'scripts/repeat_turnover_oracle_geometry.py',
        'scripts/repeat_turnover_shared_frontier.py', 'scripts/repeat_turnover_shared_frontier_review.py',
        'scripts/repeat_turnover_disjoint_meta.py', 'tests/test_repeat_turnover_disjoint_meta.py',
        'scripts/repeat_turnover_arrested_rate.py', 'scripts/repeat_turnover_arrested_rate_review.py',
        'tests/test_repeat_turnover_arrested_rate.py', 'docs/repeat_turnover_arrested_rate_development_plan.md',
        'docs/repeat_turnover_arrested_rate_results.md',
        'scripts/repeat_turnover_development_recovery.py', 'scripts/repeat_p21_barr_issue.py',
        'tests/test_repeat_turnover_source_stack.py', 'tests/test_repeat_turnover_conditional_weights.py',
        'tests/test_repeat_turnover_oracle_geometry.py', 'tests/test_repeat_turnover_shared_frontier.py',
        'docs/repeat_turnover_conditional_weight_development.md', 'docs/repeat_turnover_convex_bounds.md',
        'docs/repeat_turnover_source_stack_development.md', 'docs/repeat_turnover_shared_frontier.md',
    ]
    for name in sources:
        add('repository/'+name, repo/name)
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        stage = Path(tmp)/'historical_protein_development'
        stage.mkdir()
        entries = {}
        for name, path in sorted(files.items()):
            destination=stage/name
            destination.parent.mkdir(exist_ok=True, parents=True)
            clone_or_copy(path, destination)
            entries[name]=digest(path)
        manifest=stage/'release.sha256'
        manifest.write_text(''.join(f'{record}  {name}\n' for name, record in entries.items()))
        release_digest=digest(manifest)
        signed=backup/'published_release_copies'/('historical_protein_development_'+release_digest[:12])
        preserve(stage,signed,release_digest,len(entries),backup,manifest.name)
    verify_signed_receipt(signed,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    restored=signed/'data'
    if digest(restored/'release.sha256')!=release_digest:
        raise ValueError('The restored signed manifest differs')
    for name, expected in entries.items():
        if digest(restored/name)!=expected:
            raise ValueError('Corrupt restored file '+name)
    summary=dict(release=release_digest, files=len(entries),
                 bytes=sum((restored/n).stat().st_size for n in entries), snapshot=str(signed))
    (post/'historical_protein_development_recovery.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


if __name__=='__main__':
    print(json.dumps(preserve_development(*(Path(s).resolve() for s in sys.argv[1:5]))))
