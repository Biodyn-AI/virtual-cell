"""Use published guide count marginals and the reference Seurat classifier to call singlets."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from neural_yale_replication import get,guide_target,release


def guide_frequencies(matrix,cell_count):
    columns=matrix.tocsc(copy=True)
    columns.sum_duplicates();columns.eliminate_zeros()
    if not np.isfinite(columns.data).all() or np.any(columns.data<0) or not np.array_equal(columns.data,np.floor(columns.data)):
        raise ValueError('Expected integer guide counts')
    out=[]
    for i in range(columns.shape[1]):
        lo,hi=columns.indptr[i:i+2]
        values,n=np.unique(columns.data[lo:hi].astype(np.int64),return_counts=True)
        counts=dict(zip(values.tolist(),n.tolist()))
        if cell_count>hi-lo:counts[0]=int(cell_count-(hi-lo))
        out.append(counts)
    return out


def single_calls(matrix,guide_names,thresholds):
    matrix=matrix.tocsr(copy=True);matrix.sum_duplicates()
    thresholds=np.asarray(thresholds,dtype=float)
    if len(thresholds)!=matrix.shape[1] or len(guide_names)!=len(thresholds) or (thresholds<=0).any():
        raise ValueError('Invalid deposited guide thresholds')
    match=(matrix.data>=thresholds[matrix.indices])
    row=np.repeat(np.arange(matrix.shape[0]),np.diff(matrix.indptr))[match]
    calls=np.bincount(row,minlength=matrix.shape[0])
    positive=row[calls[row]==1]
    guide=matrix.indices[match][calls[row]==1]
    return {int(i):guide_target(guide_names[g]) for i,g in zip(positive,guide)}


def run(manifest,strict,diagnostic,thresholds=None,output=None):
    info=json.loads(strict.with_suffix('.json').read_text())
    stage,lane=info['stage'],info['lane']
    release_=release(manifest);sources={}
    bc,name,values=release_[stage,'gRNA',lane]
    guides=get(name,sources);rna=get(release_[stage,'mRNA',lane][0],sources)
    barcode={x:i for i,x in enumerate(get(bc,sources))}
    cols=np.array([i for i,b in enumerate(rna) if b.rsplit('-',1)[0] in barcode],dtype=int)
    indices=np.array([barcode[rna[i].rsplit('-',1)[0]] for i in cols],dtype=int)
    matrix=get(values,sources).tocsr()[indices]
    if any(v!=info['source_files'][k] for k,v in sources.items()):
        raise ValueError('Source guide or barcode bytes changed')
    if thresholds is None:
        freqs=guide_frequencies(matrix,len(rna))
        diagnostic.parent.mkdir(exist_ok=True,parents=True)
        with gzip.open(diagnostic,'wt') as f:
            writer=csv.writer(f,delimiter='\t')
            writer.writerow(('guide','raw_count','cells'))
            for g,d in zip(guides,freqs):
                writer.writerows((g,k,n) for k,n in sorted(d.items()))
        return
    with thresholds.open() as f:
        cutoff={r['guide']:float(r['threshold']) for r in csv.DictReader(f,delimiter='\t')}
    if set(cutoff)!=set(guides):
        raise ValueError('Seurat and source guide axes disagree')
    calls=single_calls(matrix,guides,[cutoff[g] for g in guides])
    targets=sorted(set(calls.values()))
    kept=sorted(calls)
    groups=np.array([targets.index(calls[i]) for i in kept],dtype=int)
    output.parent.mkdir(exist_ok=True,parents=True)
    with np.load(strict) as old:
        fixed={k:old[k] for k in ('genes','gene_indices','all_targets','lane','original_shape','matrix_url')}
    np.savez_compressed(output,**fixed,columns=cols[kept],groups=groups,targets=np.array(targets,dtype=str))
    info.update(cells_called=len(calls),counts=dict(zip(targets,np.bincount(groups).tolist())),
                guide_method='Seurat v4.3.0 ClassifyCells q=0.7 on guide-wise CLR')
    output.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(stage,lane,'RNA-independent singlets',len(calls),'NT',info['counts'].get('NT',0),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','strict','diagnostic'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--thresholds',type=Path);parser.add_argument('--output',type=Path)
    run(**vars(parser.parse_args()))
