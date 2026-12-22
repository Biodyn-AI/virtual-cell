"""Use frozen protein transfer weights on labeled RPPA or TMT pilots."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np
from superiority_protein import banks
from multitask_protein import sha


def readings(path, pilots):
    with path.open(newline='') as stream:
        r=csv.DictReader(stream,delimiter='\t')
        header=r.fieldnames or []
        if len(set(header))!=len(header) or set(header)!={'sample_id','tissue',*pilots}:
            raise ValueError('Expected unique sample_id, tissue and every original pilot label')
        names=[]; tissues=[]; x=[]
        for row in r:
            name=row['sample_id'].strip()
            if not name or name in names or not row['tissue'].strip():
                raise ValueError('Require unique nonempty sample ID and a lineage label')
            values=[float(row[k]) if row[k].strip() not in ('','NA','NaN') else np.nan for k in pilots]
            if np.isfinite(values).mean()<.9 or np.isinf(values).any():
                raise ValueError('Require at least 90 percent finite original pilot measurements')
            names.append(name);tissues.append(row['tissue'].strip());x.append(values)
    if not x:raise ValueError('The pilot contains no cell lines')
    return names,np.asarray(tissues),np.array(x)


def predict(model,x,tissue):
    with np.load(model,allow_pickle=False) as z:
        a=dict(z)
    with np.load(Path(model).with_name(Path(model).stem+'_trees.npz'),allow_pickle=False) as archive:
        tree_state=dict(archive)
    predictions=banks(a['x'],a['y'],a['t'],x,tissue,a['ay'],a['at'],a['z'],a['az'],forest_state=tree_state)
    return sum(w*predictions[k] for k,w in zip(a['methods'],a['weights'])).astype(np.float32)


def package(folder):
    root=folder/'portable'
    root.mkdir(exist_ok=True)
    lib=Path(__file__).resolve().parent
    for name in ('superiority_protein_predict','superiority_protein','multitask_protein'):
        shutil.copy2(lib/(name+'.py'),root)
    receipt={}
    for mode in ('rppa','tmt'):
        shutil.copy2(folder/mode/'trees.npz',root/(mode+'_trees.npz'))
        with np.load(folder/mode/'inputs.npz') as z:
            a=dict(z)
        with np.load(folder/mode/'forecasts.npz') as forecasts:
            fields={k:a[k] for k in ('x','y','t','ay','at','z','az','pilot','target')}
            np.savez_compressed(root/(mode+'.npz'),**fields,methods=forecasts['weight_names'],weights=forecasts['weight_values'])
            estimate=predict(root/(mode+'.npz'),a['xt'],a['tt'])
            reference=forecasts['transfer_stack']
            # Prediction was performed with different BLAS and forest library versions.
            max_abs=float(np.max(np.abs(estimate-reference)))
            if max_abs>3e-5: raise ValueError(f'Portable numerical replay differs for {mode}: {max_abs}')
            receipt[mode]=dict(values=estimate.size,max_absolute_difference=max_abs)
        with (root/(mode+'_example.tsv')).open('w',newline='') as stream:
            out=csv.writer(stream,delimiter='\t');out.writerow(['sample_id','tissue',*a['pilot']])
            out.writerow([a['donor'][0],a['tt'][0],*a['xt'][0]])
    (root/'README.md').write_text('''# Estimate ProCan protein abundance from 64 measured proteins and tissue

Run from the extracted directory with Python 3.11+, NumPy, SciPy and scikit-learn.

```sh
python superiority_protein_predict.py predict rppa rppa_example.tsv estimates.tsv
```

The rppa input uses Broad CCLE antibody-array measurements in their published units. The tmt input uses Gygi CCLE normalized TMT values. Both require the original named 64 pilot values and an Oncotree tissue lineage. Each row represents a human cancer cell line. Output columns are ProCan UniProt accessions in the ProCan study scale. The included historical arrays and frozen weights reconstruct the numerical regression and factor maps deterministically at runtime. New donor measurements never change the fitted weights. Tested uses and cohort limits are in the result document.
''')
    tar=folder/'superiority_protein_predictors.tar.gz'
    with tarfile.open(tar,'w:gz') as archive:
        for p in sorted(root.glob('*')):
            if p.is_file():archive.add(p,arcname=p.name)
    (folder/'portable_receipt.json').write_text(json.dumps(dict(models=receipt,archive_bytes=tar.stat().st_size,sha256=sha(tar)),indent=2)+'\n')
    print(receipt,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='stage',required=True)
    pack=sub.add_parser('package');pack.add_argument('folder',type=Path)
    run=sub.add_parser('predict');run.add_argument('mode',choices=('rppa','tmt'));run.add_argument('input',type=Path);run.add_argument('output',type=Path)
    run.add_argument('--models',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    if args.stage=='package':package(args.folder)
    else:
        model=args.models/(args.mode+'.npz')
        with np.load(model) as z:pilots=z['pilot'];targets=z['target']
        names,tissues,measurements=readings(args.input,pilots)
        scores=predict(model,measurements,tissues)
        with args.output.open('w',newline='') as stream:
            write=csv.writer(stream,delimiter='\t');write.writerow(['sample_id',*targets])
            write.writerows([[name,*values] for name,values in zip(names,scores)])
