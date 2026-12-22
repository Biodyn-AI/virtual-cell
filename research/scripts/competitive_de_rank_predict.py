"""Forecast H1 DE gene priorities and physical mean expression from a frozen model and public KOLF profiles."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from competitive_crispri import dump,load
from competitive_de_rank import model
from competitive_luan import index
from competitive_pluripotent_inputs import nour


def export(source,trainpath,sealpath,selectedpath,out):
    seal=load(sealpath);selected=load(selectedpath)
    if (sha256(source.read_bytes()).hexdigest()!=seal['donor_sha256']
            or sha256(trainpath.read_bytes()).hexdigest()!=seal['training_sha256']
            or sha256(sealpath.read_bytes()).hexdigest()!=selected['freeze_sha256']):
        raise ValueError('Training or validation selection identity changed')
    with np.load(source) as donor,np.load(trainpath) as measured:
        genes=measured['genes'];targets=measured['targets']
        source_rows=donor['effect'][np.ix_(index(donor['targets'],targets),index(donor['genes'],genes))]
        np.savez_compressed(out,train_sources=source_rows,train_targets=targets,genes=genes,control=measured['control'],
                            logfc=np.log2(measured['fc'].astype(float)),calls=measured['significant'],
                            physical=np.asarray(selected['physical']),direct=np.asarray(selected['direct']),
                            selection_sha256=np.asarray(sha256(selectedpath.read_bytes()).hexdigest()))


def forecast(bankfile,public,queries,requested,outfile=None):
    with np.load(bankfile,allow_pickle=False) as bank:
        genes=bank['genes'].tolist();training=bank['train_targets'].tolist()
        if not queries or len(set(queries))!=len(queries):raise ValueError('Provide distinct target identities')
        selected=genes if requested is None else requested
        missing=sorted(set(selected)-set(genes))
        if missing:raise ValueError('Unavailable H1 readouts: '+', '.join(missing))
        output_cols=index(genes,selected);positions={g:i for i,g in enumerate(genes)}
        rows=nour(public,queries,genes)
        train_sources=bank['train_sources'].copy()
        for matrix,names in [(rows,queries),(train_sources,training)]:
            for i,t in enumerate(names):
                if t in positions:matrix[i,positions[t]]=np.nan
        unseen=[i for i,t in enumerate(queries) if t not in training]
        # Known training perturbations receive leave-one-identity-out predictions.
        batches=([unseen] if unseen else [])+[[i] for i,t in enumerate(queries) if t in training]
        responses={}
        for group in batches:
            labels=[queries[i] for i in group]
            keep=~np.isin(training,labels)
            matrix=np.vstack([train_sources[keep],rows[group]])
            n=int(keep.sum())
            priority,means=model(matrix,np.arange(n),np.arange(n,n+len(group)),bank['logfc'][keep],
                                 bank['calls'][keep],bank['control'].astype(float))
            for j,i in enumerate(group):
                physical=means[bank['physical'].item()][j,output_cols]
                responses[queries[i]]=dict(known_KOLF_signature=bool(np.isfinite(rows[i]).any()),
                    training_identity_held_out=queries[i] in training,mean_single_cell_log=physical.tolist(),
                    mean_difference_from_H1_control=(physical-bank['control'][output_cols]).tolist(),
                    DE_priority=priority[bank['direct'].item()][j,output_cols].astype(np.float32).tolist())
        report=dict(refit_receiving_cells=False,physical_model=bank['physical'].item(),
                          priority_model=bank['direct'].item(),genes=selected,targets=responses,
                          mean_scale="mean log1p expression normalized to 53912 counts per cell",
                          selection_sha256=bank['selection_sha256'].item())
        if outfile is not None:dump(outfile,report)
        return report


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    s=cli.add_subparsers(dest='mode',required=True)
    ex=s.add_parser('export')
    for k in ('source','train','seal','selected','out'):ex.add_argument(k,type=Path)
    pred=s.add_parser('predict')
    for k in ('bank','public','output'):pred.add_argument(k,type=Path)
    pred.add_argument('--target',action='append',required=True);pred.add_argument('--gene',action='append')
    a=cli.parse_args()
    if a.mode=='export':export(a.source,a.train,a.seal,a.selected,a.out)
    else:forecast(a.bank,a.public,a.target,a.gene,a.output)
