"""Protect the complete p21 issuance and verify every file from its signed external copy."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from repeat_p21_probability109_issue import checked
from repeat_p21_probability109_originals import GROUPS
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def preserve_field(studies,backup,repo,mode):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';stage=root/'p21_probability109'
    prior=root/'p21_paired_5gy';extra=stage/'no_kinetic_features';files={}
    main=json.loads((stage/'issued.json').read_text());additional=json.loads((extra/'issued.json').read_text())
    for directory,r in ((stage,main),(extra,additional)):
        for name,expected in r['files'].items():checked(directory/name,expected)
    for name,val in main['original_public'].items():checked(stage/name,val)
    conv=json.loads(checked(stage/'conventional.json',main['conventional']).read_text())
    for p,h in conv['receipt_sources'].items():checked(Path(p),h)
    source=root/'p21_probability_new_sources'
    readers=[*repo.glob('scripts/repeat_p21_probability109*.py'),*repo.glob('tests/test_repeat_p21_probability109*.py'),
             *repo.glob('docs/repeat_p21_probability109*.md')]
    for rel in ('scripts/repeat_p21_probability_new_sources.py','scripts/repeat_p21_probability_review.py',
                'scripts/repeat_p21_paired_radiation_source.py','scripts/repeat_p21_paired_radiation_model.py',
                'scripts/repeat_p21_paired_radiation_overlap.py','scripts/repeat_p53_nutlin_source.py','scripts/repeat_p53_feedback.py',
                'scripts/repeat_turnover_external_data.py','scripts/repeat_turnover_sparse_source.py'):
        readers.append(repo/rel)
    files.update({'repo/'+str(p.relative_to(repo)):p for p in readers if mode=='result' or not p.name.endswith('_results.md')})
    if mode=='issue':
        paths=[p for p in stage.rglob('*') if p.is_file() and p.suffix in ('.json','.npz')
               and 'footprint' not in p.name and not p.name.endswith('_restore.json') and 'outcomes' not in p.parts]
        files.update({'family109/'+str(p.relative_to(stage)):p for p in paths})
        refs=[Path(p) for p in conv['receipt_sources']]+[prior/'held_results.json',prior/'issue_manifest.json',
          root/'sources_followup/feedforward/annotation.csv',root/'sources_followup/feedforward/traces_Texas.csv',
          root/'sources_followup/feedforward/sources.json',root/'sources_followup/p21/zsd79s262s.zip',
          root/'sources_followup/p21/sheng_files.json',root/'harvard/MS2_analysis_scripts_20200603/M20170724_dataMatrices_final.mat',
          source/'source_qualification.json']+[Path(p) for p in main['original_public'] if Path(p).is_absolute()]
        files.update({'physical/'+str(p.relative_to(root)):p for p in refs if p.is_relative_to(root)})
        original=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/f82_original_chronos'
        files.update({'public_engine/'+p:p0 for p in ('issue_paired.py','run_paired.py','paired.py','prepare_runtime.py','mapped_state.py','source_verified.json','verified.json')
                      for p0 in [original/p]})
        for rel in ('f74_original_chronos/issue_f74.py','separate_p53_panels/separate_bank.py','signed_public_weights/verified.json'):
            files['public_engine/'+rel]=original.parent/rel
        for group in GROUPS:
            p=stage/(group+'_public_input.npz')
            with np.load(p) as b:ids=b['ids']
            for engine,num in [('chronos2',21),('chronos3',103)]:
                bank=stage/'public'/(group+'_'+engine+'.npz');receipt=json.loads(bank.with_suffix('.json').read_text())
                if (digest(p),digest(bank),receipt['steps'],receipt['quantiles'])!=(receipt['packet'],receipt['bank'],6,num):
                    raise ValueError('Incomplete original release')
                with np.load(bank) as b:native=b['full_quantiles'];np.testing.assert_equal(b['ids'],ids)
                for pos in range(0,len(ids),64):
                    block=stage/'public_raw'/engine/group/(str(pos)+'.npz')
                    with np.load(checked(block,receipt['chunks'][block.name])) as b:
                        np.testing.assert_equal(b['native'],b['repeat']);np.testing.assert_equal(b['native'],native[pos:pos+len(b['ids'])]);np.testing.assert_equal(b['ids'],ids[pos:pos+len(b['ids'])])
    elif mode=='result':
        files['repo/scripts/repeat_p21_missingness_bounds.py']=repo/'scripts/repeat_p21_missingness_bounds.py'
        files['results/support_issue.json']=stage/'support/verified.json'
        files['results/support_results.json']=stage/'support/results.json'
        files['results/support_summary.json']=repo/'results/repeat_p21_probability109_support_summary.json'
        files['results/native_quantile_order.json']=stage/'quantile_audit/verified.json'
        files['results/population_issue.json']=stage/'population/verified.json'
        files['results/population_results.json']=stage/'population/results.json'
        files['results/population_summary.json']=repo/'results/repeat_p21_probability109_population_summary.json'
        files['repo/tests/test_repeat_p21_missingness_bounds.py']=repo/'tests/test_repeat_p21_missingness_bounds.py'
        files.update({'results/'+p.name:p for p in [stage/'issue_restore.json',stage/'results.json',stage/'independent_metrics.json',
         stage/'missingness_bounds.json',repo/'results/repeat_p21_probability109_missingness.json',
         *(stage/'outcomes').glob('*.npz'),repo/'results/repeat_p21_probability109_summary.json']})
    else:raise ValueError('Unknown archive')
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        prep=Path(tmp)/'snapshot';prep.mkdir();manifest={}
        for name,p in sorted(files.items()):
            dest=prep/name;dest.parent.mkdir(parents=True,exist_ok=True);clone_or_copy(p,dest);manifest[name]=digest(p)
        inventory=prep/'release.sha256';inventory.write_text(''.join(f'{v}  {n}\n' for n,v in manifest.items()))
        checksum=digest(inventory);dest=backup/'published_release_copies'/('p21_f109_'+mode+'_'+checksum[:12])
        preserve(prep,dest,checksum,len(manifest),backup,inventory.name)
    verify_signed_receipt(dest,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for name,val in {**manifest,'release.sha256':checksum}.items():checked(dest/'data'/name,val)
    save_json(stage/(mode+'_restore.json'),dict(sha256=checksum,snapshot=str(dest),files=len(manifest),bytes=sum(p.stat().st_size for p in files.values()),
        registered=digest(stage/'issued.json'),supplement=digest(extra/'issued.json'),stage=mode))


if __name__=='__main__':preserve_field(*(Path(p).resolve() for p in sys.argv[2:5]),mode=sys.argv[1])
