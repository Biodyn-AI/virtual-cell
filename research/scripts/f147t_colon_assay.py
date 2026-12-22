"""Read the published F147T assay and preserve independent replicates on the original fold-change scale."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook

from f147t_colon_forecast import STUDY, ASSAY
from f147t_colon_score import aggregate_guides
from organoid_trplet import digest


def verify_logbase(frequencies, observed):
    with np.errstate(divide='ignore',invalid='ignore'):
        expected=np.log10(frequencies[:,:,1:,:]/frequencies[:,:,:1,:])
    finite=np.isfinite(observed)&np.isfinite(expected)
    if not finite.any() or not np.array_equal(np.isfinite(observed),np.isfinite(expected)):
        raise ValueError('Native frequency and fold-change missingness differ')
    err=float(np.max(abs(expected[finite]-observed[finite])))
    if err>1e-5:raise ValueError(f'Native fold changes fail independent log10 frequency reconstruction: {err}')
    return err


def prepare(root):
    study=root/'analyses'/STUDY
    source=root/'source-archives'/STUDY
    receipt=json.loads((source/'assay_receipt.json').read_text())
    if receipt['forecast_seal_sha256']!=digest(study/'global_seal.json') or receipt['sha256']!=digest(source/ASSAY):
        raise ValueError('Forecast chronology or source checksum changed')
    book=load_workbook(source/ASSAY,read_only=True,data_only=True)
    records=book['Sheet1'].iter_rows(min_row=6,values_only=True)
    header=list(next(records))
    states=['EAV','TP53AV']
    def columns(prefix,days):
        return [header.index(f'{prefix}_{state}-Day{day}-Rep-{rep}') for state in states for day in days for rep in [1,2,3,4]]
    normcols=columns('Normalized count frequency',[7,21,36])
    nativecols=columns('log fold change',[21,36])
    guidecol=header.index('Probeset ID');genecol=header.index('Target Gene Symbol')
    guides=[];symbols=[];freq=[];lfc=[]
    for row in records:
        guides.append(row[guidecol])
        symbols.append(row[genecol])
        freq.append([row[c] for c in normcols])
        lfc.append([row[c] for c in nativecols])
    book.close()
    if any(not isinstance(guide,str) or not re.fullmatch('[ACGT]{20}',guide) for guide in guides):
        raise ValueError('Unexpected guide identifier format')
    frequencies=np.asarray(freq,dtype=float).reshape(-1,2,3,4);lfcs=np.asarray(lfc,dtype=float).reshape(-1,2,2,4)
    err=verify_logbase(frequencies,lfcs)
    unique,counts=np.unique(guides,return_counts=True)
    dup=np.isin(guides,unique[counts>1])
    symbols=np.asarray(symbols,dtype=str)
    controls=symbols=='Non-Targeting Control'
    single=np.array([bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',v)) and v!='None' for v in symbols])
    keep=single&~controls&~dup
    genes,_,rep,guide_counts=aggregate_guides(lfcs[keep].reshape(keep.sum(),16),symbols[keep],1)
    # The paper reports log2 frequencies; all native spreadsheet LFCs reconstruct as log10.
    # Retain exactly those published values. The positive base-conversion factor preserves every rank.
    target=study/'assay_depletion.npz'
    np.savez_compressed(target,genes=genes,guide_counts=guide_counts,states=['WT','KO'],days=[21,36],
        replicate_scores=rep.reshape(-1,2,2,4).transpose(1,2,0,3))
    record=dict(source_sha256=receipt['sha256'],prepared_sha256=digest(target),worksheet='Sheet1',header_row=6,
        guide_rows=len(keep),unique_guides=int(len(unique)),duplicate_guide_rows=int(dup.sum()),non_targeting_rows=int(controls.sum()),
        missing_or_multiple_target_rows=int((~single&~controls).sum()),single_target_rows=int(keep.sum()),
        dropped_for_nonfinite=int(sum(~np.isfinite(lfcs[keep]).all(axis=(1,2,3)))),
        matched_replicate_lfcs_verified=int(np.isfinite(lfcs).sum()),native_log_base=10,
        native_log10_max_error=err,zero_frequencies=int((frequencies==0).sum()),
        gene_symbols=len(genes),at_least_two_guides=int((guide_counts>=2).sum()),
        genes_by_unique_guides={str(k):int((guide_counts==k).sum()) for k in np.unique(guide_counts)},
        gene_matching='Exact frozen target symbols shared with published single-gene guide labels',
        normalized_columns=[header[c] for c in normcols],fold_change_columns=[header[c] for c in nativecols])
    (study/'assay_depletion.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);prepare(p.parse_args().root)
