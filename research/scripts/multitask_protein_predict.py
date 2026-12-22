"""Export and run the cross-laboratory CCLE-to-ProCan protein forecasters."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import tarfile

import numpy as np

from multitask_protein import base_forecasts, choose_weights
from vhcell.landmark_transfer import LandmarkTransfer


def read_pilots(path, landmarks):
    with Path(path).open(newline='') as stream:
        table = csv.DictReader(stream, delimiter='\t')
        required = {'sample_id','tissue',*landmarks}
        if not table.fieldnames or len(set(table.fieldnames)) != len(table.fieldnames) or not required.issubset(table.fieldnames):
            raise ValueError('Provide unique sample_id, tissue, and named UniProt accession columns')
        ids, tissues, values = [], [], []
        for record in table:
            ids.append(record['sample_id'].strip())
            tissues.append(record['tissue'].strip())
            values.append([float(record[a]) if record[a].strip().lower() not in ('','na','nan') else np.nan for a in landmarks])
    x = np.asarray(values, dtype=float)
    if not ids or not all(ids) or len(set(ids))!=len(ids) or np.isinf(x).any():
        raise ValueError('Provide nonempty unique sample IDs and finite measured values')
    if np.min(np.isfinite(x).mean(1)) < .9:
        raise ValueError('At least 90% of the pilot must be measured for every sample')
    return ids, np.asarray(tissues,dtype=str), x


def estimate_weights(a):
    x,y,t,folds = (a[k] for k in ('x','y','tissue','folds'))
    for i, f in enumerate(sorted(set(folds))):
        mask = folds == f
        pp = base_forecasts(x[~mask],y[~mask],t[~mask],x[mask],t[mask])
        if i == 0:
            names = list(pp)
            oof = np.empty((len(names),len(y),y.shape[1]),dtype='float32')
        for j,name in enumerate(names):
            oof[j,mask] = pp[name]
    return np.array(names), choose_weights(oof, y)[0]


def forecast(pack, x, tissue, method):
    if method == 'shared':
        return LandmarkTransfer.load(pack/'shared_model.npz').predict(x)
    a = np.load(pack/'historical.npz',allow_pickle=False)
    members = base_forecasts(a['x'],a['y'],a['tissue'],x,tissue)
    return np.einsum('m,mnt->nt',a['weights'],np.stack([members[n] for n in a['members']]))


def build(folder):
    pack=folder/'portable'
    pack.mkdir(exist_ok=True)
    src=Path(__file__).resolve().parent
    a=np.load(folder/'training_inputs.npz',allow_pickle=False)
    names, weights=estimate_weights(a)
    np.savez_compressed(pack/'historical.npz',x=a['x'],y=a['y'],tissue=a['tissue'],members=names,weights=weights)
    shutil.copyfile(folder/'shared_model.npz',pack/'shared_model.npz')
    labels={'landmarks':a['landmarks'].tolist(),'targets':a['targets'].tolist(),'tissues':sorted(set(a['tissue']))}
    (pack/'labels.json').write_text(json.dumps(labels,indent=2)+'\n')
    (pack/'vhcell').mkdir(exist_ok=True)
    (pack/'vhcell/__init__.py').write_text('')
    shutil.copyfile(src.parent/'src/vhcell/landmark_transfer.py',pack/'vhcell/landmark_transfer.py')
    for script in ('multitask_protein.py','multitask_protein_predict.py'):
        shutil.copyfile(src/script,pack/script)
    (pack/'README.md').write_text(
        '# CCLE pilot to ProCan protein abundance\n\n'
        'Install NumPy and SciPy on Python 3.11+. Run '
        '`python multitask_protein_predict.py predict . pilot.tsv estimates.tsv --method specialist`. '
        'The primary task-independent model uses `--method shared`. Read `labels.json` for the 64 required UniProt accessions '
        'and training tissue labels. Use a TSV with sample_id, tissue, and the 64 source assay columns in any order. '
        'Supply normalized CCLE TMT values on the original laboratory scale. Blank or NA entries are accepted with at least '
        '58 of 64 observed values. Unknown or blank tissue labels receive no tissue matches. Both models estimate 3,606 '
        'nonlandmark ProCan DIA abundances on their published scale. Compare an individual protein across cell lines. '
        'Testing used separately measured public cell-line assays. A physically reduced TMT panel or a new laboratory needs validation.\n')
    frozen=np.load(folder/'forecasts.npz')
    checked={}
    for mode,name in [('shared','shared_landmark'),('specialist','protein_stack_pool')]:
        fresh=forecast(pack,a['xtest'],a['test_tissue'],mode).astype('float32')
        error=float(abs(fresh-frozen[name]).max())
        if error>2e-5:
            raise ValueError(f'Portable {mode} differs from stored forecasts by {error}')
        checked[mode]={'values':fresh.size,'maximum_absolute_error':error}
    (pack/'verification.json').write_text(json.dumps(checked,indent=2)+'\n')
    with tarfile.open(folder/'multitask_protein_predictors.tar.gz','w:gz') as archive:
        for path in sorted(pack.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                archive.add(path,arcname=path.relative_to(pack),recursive=False)
    print(json.dumps(checked))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='operation',required=True)
    exp=sub.add_parser('export')
    exp.add_argument('folder',type=Path)
    p=sub.add_parser('predict')
    p.add_argument('pack',type=Path)
    p.add_argument('pilot',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--method',choices=['shared','specialist'],default='specialist')
    args=parser.parse_args()
    if args.operation=='export':
        build(args.folder)
        return
    labels=json.loads((args.pack/'labels.json').read_text())
    ids,t,x=read_pilots(args.pilot,labels['landmarks'])
    pred=forecast(args.pack,x,t,args.method)
    with args.out.open('w',newline='') as stream:
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
        writer.writerow(['sample_id',*labels['targets']])
        for sample,values in zip(ids,pred):
            writer.writerow([sample,*values])


if __name__=='__main__':
    main()
