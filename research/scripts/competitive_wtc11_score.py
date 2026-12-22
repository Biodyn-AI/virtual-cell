"""Control-anchor frozen human stem-cell RNA forecasts in the WTC-11 external assay."""
import argparse
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from competitive_arc_reference import digest
from competitive_arc_reference_external import evaluate
from competitive_arc_reference_pds import compare_ranks
from competitive_crispri import dump,load
from competitive_pluripotent_inputs import unique_indices
from competitive_wtc11 import matched_effects


def chunks(matrix,n_features,n_cells):
    pointers=matrix['indptr'][:]
    for start in range(0,n_cells,1024):
        end=min(start+1024,n_cells)
        lo,hi=pointers[start],pointers[end]
        counts=sparse.csr_matrix((matrix['data'][lo:hi],matrix['indices'][lo:hi],pointers[start:end+1]-lo),
                                 shape=(end-start,n_features))
        yield start,end,counts


def aggregate(matrix_file,assignments,freeze,out,processed_feature_ids=None,*,h1_normalizer=53912.):
    if not np.isfinite(h1_normalizer) or h1_normalizer<=0:raise ValueError('Expected a finite positive normalization scale')
    with np.load(freeze/'forecasts.npz') as bank:
        genes=bank['genes'].tolist();targets=bank['targets'].tolist()
    with np.load(assignments) as donor:
        barcodes=donor['barcodes'].tolist()
        if len(set(barcodes))!=len(barcodes):raise ValueError('Repeated assigned barcode')
        annotated={b:('NT' if t in {'NT','non-targeting','non-targeting_control'} or t.startswith('non-targeting_') else t)
                   for b,t in zip(barcodes,donor['targets'].tolist())}
    with h5py.File(matrix_file) as source:
        m=source['matrix'];shape=m['shape'][:]
        cells=m['barcodes'].asstr()[:];features=m['features/name'].asstr()[:]
        if len(set(cells))!=len(cells):raise ValueError('Repeated RNA barcode')
        feature_type=m['features/feature_type'].asstr()[:]
        expression=np.flatnonzero(feature_type=='Gene Expression')
        if processed_feature_ids is not None:
            # Use the deposited AnnData feature axis for both the UMI denominator and readouts.
            retained=processed_feature_ids.read_text().splitlines()
            feature_ids=m['features/id'].asstr()[:]
            expression=expression[np.isin(feature_ids[expression],retained)]
            if not len(retained) or len(set(retained))!=len(retained) or len(expression)!=len(retained) or set(feature_ids[expression])!=set(retained):
                raise ValueError('Processed gene IDs must uniquely identify original gene-expression features')
        gi,source_cols=unique_indices(features[expression].tolist(),genes)
        readouts=[genes[i] for i in gi]
        conditions=set(targets)|{'NT'}
        labels=[(b.rsplit('-',1)[-1],annotated[b]) if annotated.get(b) in conditions else None for b in cells]
        batch_keys=sorted({x for x in labels if x is not None})
        ids={k:i for i,k in enumerate(batch_keys)}
        group=np.array([ids.get(x,-1) for x in labels])
        depths=np.zeros(len(cells),np.int64)
        for lo,hi,x in chunks(m,*shape):
            depths[lo:hi]=np.asarray(x[:,expression].sum(axis=1)).ravel()
        active=(group>=0)&(depths>0)
        frequency=Counter(labels[j] for j in np.flatnonzero(active))
        eligible={k for k,n in frequency.items() if frequency.get((k[0],'NT'),0)>=50 and n>=50}
        keep=np.array([x in eligible for x in labels])&active
        scales={'h1_depth':float(h1_normalizer),'wtc_depth':float(np.median(depths[keep]))}
        sums={k:np.zeros((len(ids),len(readouts)),dtype=np.float64) for k in scales}
        for lo,hi,counts in chunks(m,*shape):
            selected=keep[lo:hi];n=selected.sum()
            if not n:continue
            xt=counts[selected][:,expression[source_cols]].astype(float)
            group_sum=sparse.csr_matrix((np.ones(n),(group[lo:hi][selected],np.arange(n))), shape=(len(ids),n))
            per_entry_depth=np.repeat(depths[lo:hi][selected],np.diff(xt.indptr))
            originals=xt.data.copy()
            for label,depth in scales.items():
                xt.data=np.log1p(originals*depth/per_entry_depth)
                sums[label]+=(group_sum@xt).toarray()
    arrays={};batch_receipts={};parts={}
    for scale,matrix in sums.items():
        groups={key:matrix[i] for key,i in ids.items()}
        included,arrays[scale],coverage=matched_effects(groups,frequency,targets)
        for batch in sorted(set(b for b,_ in eligible)):
            valid={k:v for k,v in frequency.items() if k[0]==batch}
            local,values,_=matched_effects(groups,valid,targets)
            parts[scale+'_'+batch]=values
            batch_receipts[batch]=local
    np.savez_compressed(out/'observed.npz',genes=np.array(readouts),targets=np.array(included),**arrays,**parts,
                       **{'targets_'+k:np.array(v) for k,v in batch_receipts.items()})
    dump(out/'observed.json.gz',dict(scales=scales,barcodes_tenx=len(cells),assigned_barcodes=len(annotated),
         assigned_joined=sum(b in annotated for b in cells),eligible_cells=int(keep.sum()),source_features=len(features),
         readouts=len(readouts),coverage=coverage,controls={b:frequency[b,'NT'] for b in batch_receipts},
         all_eligible_target_cells={t:sum(v for (b,n),v in frequency.items() if n==t) for t in targets},
         missing_targets=sorted(set(targets)-set(included)),observed_sha256=digest(out/'observed.npz'),
         **({'processed_feature_ids_sha256':digest(processed_feature_ids),'depth_genes':len(expression)}
            if processed_feature_ids is not None else {})))


def compare(y,targets,genes,forecasts):
    report=evaluate(y,targets,genes,forecasts)
    columns=np.asarray(genes)
    for label,values in forecasts.items():
        errors={t:float(np.mean(np.abs(y[i,columns!=t]-values[i,columns!=t]))) for i,t in enumerate(targets)}
        row=report['scores'][label];row['mae']=float(np.mean(list(errors.values())));row['errors']=errors
    report['paired_joint']={}
    for name,other in report['scores'].items():
        if name=='joint':continue
        primary=report['scores']['joint']
        report['paired_joint'][name]={'pds':compare_ranks(primary['per_target'],other['per_target']),
                                      'mae_reduction':compare_ranks(other['errors'],primary['errors'])}
    return report


def score(frozen,observed,output,conditional=None):
    lock=load(frozen/'seal.json.gz')
    if digest(frozen/'forecasts.npz')!=lock['forecasts']:raise ValueError('Changed primary predictions')
    receipt=load(observed/'observed.json.gz')
    if digest(observed/'observed.npz')!=receipt['observed_sha256']:raise ValueError('Changed observed contrasts')
    reports={}
    with np.load(frozen/'forecasts.npz') as bank,np.load(observed/'observed.npz') as matrix:
        targets,genes=matrix['targets'].tolist(),matrix['genes'].tolist()
        ti={s:i for i,s in enumerate(bank['targets'].tolist())};gi={s:i for i,s in enumerate(bank['genes'].tolist())}
        contrasts={k:bank[k][:,[gi[g] for g in genes]] for k in ('joint','liu')}
        if conditional is not None:
            if digest(conditional)!="e5a1021e5309c8350ad560e21992b1f402211ce63a32fc2f86d2894a563a99b0":
                raise ValueError("Conditional predictions differ from their independently sealed WTC-11 archive")
            with np.load(conditional) as add:
                if add['targets'].tolist()!=bank['targets'].tolist() or add['genes'].tolist()!=bank['genes'].tolist():
                    raise ValueError('Different conditional or primary axes')
                contrasts['conditional']=add['conditional'][:,[gi[g] for g in genes]]
        contrasts['unchanged']=np.zeros_like(contrasts['joint'])
        for key in matrix.files:
            if key in {'genes','targets'} or key.startswith('targets_'):continue
            split=key.split('_',2);names=targets if len(split)==2 else matrix['targets_'+split[-1]].tolist()
            rows=[ti[t] for t in names]
            predictions={k:v[rows] for k,v in contrasts.items()}
            reports[key]=compare(matrix[key],names,genes,predictions)
            if len(split)==2 and 'CTBP1' in names:
                supported=np.array([t!='CTBP1' for t in names])
                other_names=[t for t in names if t!='CTBP1']
                reports[key+'_strict_liu']=compare(matrix[key][supported],other_names,genes,
                                                    {k:v[supported] for k,v in predictions.items()})
    dump(output,dict(frozen=lock,conditional_sha256=digest(conditional) if conditional else None,observation=receipt,reports=reports))
    for key in ('h1_depth','wtc_depth'):
        print(key, {k:[r['mean_pds'],r['top1'],r['mae'],r['mean_correlation']] for k,r in reports[key]['scores'].items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
    for name,args in [('aggregate',('matrix_file','assignments','freeze','out')),('score',('frozen','observed','output'))]:
        child=s.add_parser(name)
        for a in args:child.add_argument(a,type=Path)
        if name=='score':child.add_argument('--conditional',type=Path)
        if name=='aggregate':child.add_argument('--h1-normalizer',type=float,default=53912.)
        if name=='aggregate':child.add_argument('--processed-feature-ids',type=Path)
    options=vars(p.parse_args());{'aggregate':aggregate,'score':score}[options.pop('mode')](**options)
