"""Export the selected landmark probability model, then verify all released queries after restoration."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import numpy as np
import pandas as pd
from organoid_trplet import digest
from pancrispr_rare_head import STUDY,PRIMARY,SECOND
from predict_pancrispr_rare import predict


def export(root):
    a=root/'analyses'
    study=a/STUDY
    directory=study/'portable'
    directory.mkdir(exist_ok=True)
    m=json.loads((study/'model.json').read_text())
    if m['selected']!='local_kernel':
        raise ValueError('This lightweight export is specifically for the selected local-kernel model')
    source_keys=('genes','pilot','prevalence','xmean','xsd','xmedian','zmean','mean','sd','frequency','continuous','event','logistic')
    lab_keys=('input_shift','prior','xmean','local_z','correction')
    for name in m['model_hashes']:
        if digest(study/name)!=m['model_hashes'][name]:
            raise ValueError('Source model fingerprint changed')
        with np.load(study/name) as fitted:
            keys=source_keys if name=='historical.npz' else lab_keys
            np.savez_compressed(directory/name,**{k:fitted[k] for k in keys})
    (directory/'model.json').write_text(json.dumps({k:m[k] for k in ('selected','libraries','pilot','targets')},indent=2)+'\n')
    shutil.copyfile(Path(__file__).with_name('predict_pancrispr_rare.py'),directory/'predict.py')
    with np.load(a/PRIMARY/'inputs.npz') as b:
        np.savez_compressed(directory/'example.npz',genes=b['pilot'],ids=b['ids'][:1],effects=np.where(b['measured_pilot'][:1],b['test_pilot'][:1],np.nan))
        example_id=str(b['ids'][0])
    lib=pd.read_csv(a/PRIMARY/'roster.csv').set_index('ScreenID').loc[example_id,'Library']
    (directory/'README.md').write_text(f"""# Nominate uncommon cancer cell-line dependencies

Run `python predict.py . example.npz out.npz --library {lib}` after extracting this archive.
The only numerical dependency is NumPy. Supply an NPZ with unique Entrez gene IDs in `genes`,
sample IDs in `ids` and a sample-by-gene `effects` matrix. Use the same Broad Chronos scale and
a supported library, Avana or Humagne-CD. At least 90% of the 192 known pilot genes must be finite.
The fitted library-specific model estimates risk of a gene effect below −0.5. The output contains
target Entrez identifiers, historical prevalence, sample scores, and the 100 highest-scoring
genes among those depleted in at most 10% of historical patients. Higher scores indicate higher
estimated depletion probability. Validate calibration before using scores in a new laboratory.
""")
    file=directory/'l200_rare_predictor.tar.gz'
    with tarfile.open(file,'w:gz') as archive:
        for name in ('model.json','predict.py','README.md','example.npz',*m['model_hashes']):
            archive.add(directory/name,arcname=name)
    checked=0
    max_diff=0.
    matches=0
    with tempfile.TemporaryDirectory() as work:
        restored=Path(work)
        with tarfile.open(file,'r:gz') as bundle:
            bundle.extractall(restored,filter='data')
        for cohort,tag in [(PRIMARY,'primary'),(SECOND,'second')]:
            folder=a/cohort
            with np.load(folder/'inputs.npz') as b,np.load(study/(tag+'.npz')) as exp:
                np.testing.assert_array_equal(b['ids'],exp['ids'])
                ix=list(exp['methods']).index(m['selected'])
                expected=exp['probability'][ix]
                eligible=exp['prevalence']<=.1
                genes=exp['genes']
                pilots=b['pilot']
                x=np.where(b['measured_pilot'],b['test_pilot'],np.nan)
                groups=pd.read_csv(folder/'roster.csv').set_index('ScreenID').loc[b['ids']].Library.to_numpy(str)
                for library in sorted(set(groups)):
                    use=groups==library
                    np.savez_compressed(restored/'test.npz',ids=b['ids'][use],effects=x[use,::-1],genes=pilots[::-1])
                    predict(restored,restored/'test.npz',restored/'out.npz',library)
                    with np.load(restored/'out.npz') as out:
                        difference=np.abs(out['scores']-expected[use]).max()
                        reference=genes[eligible][np.argsort(-expected[use][:,eligible],axis=1,kind='stable')[:,:100]]
                        if difference>1e-5 or not np.array_equal(reference,out['top100']):
                            raise ValueError('Portable nominations or probabilities differ')
                        max_diff=max(max_diff,float(difference))
                        matches+=int((reference==out['top100']).sum())
                        checked+=int(use.sum())
    receipt=dict(file=file.name,sha256=digest(file),bytes=file.stat().st_size,target_genes=m['targets'],pilot=m['pilot'],restored_donors=checked,
                 verified_ordered_nominations=matches,max_score_disagreement=max_diff)
    (directory/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')


def verify_reserve(root):
    a=root/'analyses'
    study=a/STUDY
    tag='2026-12-05-pancrispr-reserve'
    archive=study/'portable/l200_rare_predictor.tar.gz'
    expected_hash=json.loads((study/'portable/verification.json').read_text())['sha256']
    if digest(archive)!=expected_hash:
        raise ValueError('Portable artifact changed')
    largest=0.
    checks=0
    with tempfile.TemporaryDirectory() as work,np.load(a/tag/'inputs.npz') as q,np.load(study/(tag+'.npz')) as bank:
        dest=Path(work)
        with tarfile.open(archive,'r:gz') as f:
            f.extractall(dest,filter='data')
        vals=bank['probability'][list(bank['methods']).index('local_kernel')]
        np.testing.assert_array_equal(q['ids'],bank['ids'])
        eligible=bank['prevalence']<=.1
        for lab in sorted(set(q['library'])):
            use=q['library']==lab
            np.savez(dest/'new.npz',ids=q['ids'][use],genes=q['pilot'][::-1],effects=q['fitness'][use,::-1])
            predict(dest,dest/'new.npz',dest/'checked.npz',lab)
            with np.load(dest/'checked.npz') as verified:
                largest=max(largest,float(abs(verified['scores']-vals[use]).max()))
                choices=bank['genes'][eligible][np.argsort(-vals[use][:,eligible],axis=1,kind='stable')[:,:100]]
                np.testing.assert_array_equal(choices,verified['top100'])
                checks+=choices.size
        if largest>1e-5:
            raise ValueError('Reserve scores differ')
    receipt=dict(model_sha256=expected_hash,forecast_sha256=digest(study/(tag+'.npz')),ranked_nominations=checks,maximum_score_difference=largest)
    (study/'portable/reserve_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--verify-reserve',action='store_true')
    args=parser.parse_args()
    (verify_reserve if args.verify_reserve else export)(args.root)
