"""Use the frozen 80-input model to forecast two independent assay panels."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np
from vhcell.landmark_transfer import LandmarkTransfer


def labels(axes, mode):
    if mode=='pilot':
        left,p1,right,p2='protein_pilots','CCLE','drug_pilots','CTRP'
    else:
        left,p1,right,p2='protein_targets','ProCan','drug_targets','GDSC2'
    return [f'{p1}:{v}' for v in axes[left]] + [f'{p2}:{v}' for v in axes[right]]


def read_input(path,axes):
    columns=labels(axes,'pilot')
    with path.open(newline='') as stream:
        table=csv.DictReader(stream,delimiter='\t')
        if not table.fieldnames or len(set(table.fieldnames))!=len(table.fieldnames) or not {'sample_id',*columns}.issubset(table.fieldnames):
            raise ValueError('Provide a sample_id and all distinct CCLE and CTRP columns')
        ids=[]; values=[]
        for row in table:
            ids.append(row['sample_id'].strip())
            values.append([float(row[n]) if row[n].strip().lower() not in ('','nan','na') else np.nan for n in columns])
    x=np.array(values,dtype=float)
    if not ids or not all(ids) or len(set(ids))!=len(ids) or np.isinf(x).any():
        raise ValueError('Sample IDs must be unique and measured values finite')
    mid=len(axes['protein_pilots'])
    if (np.isfinite(x[:,:mid]).mean(1)<.9).any():
        raise ValueError('Insufficient CCLE pilot coverage')
    if (np.isfinite(x[:,mid:]).mean(1)<.75).any():
        raise ValueError('Insufficient CTRP pilot coverage')
    return ids,x


def export(root):
    bundle=root/'portable'
    (bundle/'vhcell').mkdir(exist_ok=True,parents=True)
    (bundle/'vhcell/__init__.py').write_text('')
    repo=Path(__file__).resolve().parents[1]
    shutil.copyfile(repo/'src/vhcell/landmark_transfer.py',bundle/'vhcell/landmark_transfer.py')
    shutil.copyfile(__file__,bundle/'multitask_joint_predict.py')
    for s in ('shared_joint_model.npz','axes.json'):
        shutil.copyfile(root/s,bundle/s)
    axes=json.loads((bundle/'axes.json').read_text())
    a=np.load(root/'training_inputs.npz')
    labels_in=labels(axes,'pilot')
    with (bundle/'example.tsv').open('w',newline='') as stream:
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
        writer.writerow(['sample_id',*labels_in])
        writer.writerow(['example',*a['xtest'][0]])
    with np.load(root/'forecasts.npz') as predictions:
        frozen=np.column_stack([predictions['both__protein__joint_shared'],predictions['both__drug__joint_shared']])
    forecast=LandmarkTransfer.load(bundle/'shared_joint_model.npz').predict(a['xtest']).astype('float32')
    deviation=float(abs(forecast-frozen).max())
    if deviation>1e-5:
        raise ValueError('Exported joint model failed numerical replay')
    receipt={'held_lines':len(forecast),'protein_outputs':len(axes['protein_targets']),'drug_outputs':len(axes['drug_targets']),
             'forecast_values':int(forecast.size),'maximum_absolute_error':deviation}
    (bundle/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (bundle/'README.md').write_text(
        '# A joint predictor of protein abundance and drug sensitivity\n\n'
        'Run `python multitask_joint_predict.py predict . example.tsv estimates.tsv` after extraction using Python 3.11+ and NumPy. '
        'Inputs are 64 UniProt accessions prefixed CCLE: on the Gygi normalized TMT scale and 16 numeric compound IDs prefixed '
        'CTRP: on the Broad CTRPv2.2 curve-area scale. Use at least 58 protein and 12 drug measurements. '
        'A labeled file may reorder the columns. The model predicts 3,606 ProCan DIA abundances and 170 distinct GDSC2 curve AUCs '
        'in their original study units. Grouped training used 85 historical human cancer cell-line models. '
        'Public full-screen measurements supplied the masked input panels during testing. The measured source assay scales are necessary.\n')
    with tarfile.open(root/'multitask_joint_predictor.tar.gz','w:gz') as archive:
        for path in sorted(bundle.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                archive.add(path,arcname=path.relative_to(bundle),recursive=False)
    print(json.dumps(receipt))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='operation',required=True)
    build=sub.add_parser('export')
    build.add_argument('folder',type=Path)
    p=sub.add_parser('predict')
    p.add_argument('folder',type=Path)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.operation=='export':
        export(args.folder)
        return
    axes=json.loads((args.folder/'axes.json').read_text())
    ids,x=read_input(args.input,axes)
    predicted=LandmarkTransfer.load(args.folder/'shared_joint_model.npz').predict(x)
    with args.output.open('w',newline='') as stream:
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
        writer.writerow(['sample_id',*labels(axes,'target')])
        for i,row in zip(ids,predicted):
            writer.writerow([i,*row])


if __name__=='__main__':
    main()
