"""Recover documented historical Harvard fields across two optical background conventions."""
import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from repeat_p53_nutlin_source import native_variable,numeric_at
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def match_background_offsets(query,reference):
    # The earlier deposit subtracts the smallest fluorescence along the trajectory.
    # Differencing within the historical input cancels that arbitrary additive offset.
    centered=reference-reference[:,:1]
    result=np.full(len(query),-1)
    for i,series in enumerate(query-query[:,:1]):
        indices=np.flatnonzero(np.max(np.abs(centered-series),axis=1)<4e-5)
        if len(indices)==1:result[i]=indices[0]
    unique,counts=np.unique(result[result>=0],return_counts=True)
    result[np.isin(result,unique[counts!=1])]=-1
    return result


def recover(folder):
    packet=folder/'harvard_wt_early.npz';mat=folder.parent/'harvard/MS2_analysis_scripts_20200603/M20170724_dataMatrices_multipleDoses.mat';ann=loadmat(mat,variable_names=['annotation'],simplify_cells=True)['annotation']
    source_rows=np.flatnonzero(ann[:,0]=='M20170724_5_5Gy');i,j=np.broadcast_arrays(source_rows[:,None],(np.arange(1,17)*4-1)[None,:]);original=numeric_at(native_variable(mat,'traces_CFP'),(i,j))
    with np.load(packet,allow_pickle=False) as x:
        before=x['upstream'];mapping=match_background_offsets(before,original);seen=mapping>=0
        cells=np.full(len(seen),'',dtype='<U90');fields=cells.copy();ix=source_rows[mapping[seen]]
        fields[seen]=[f'{g}_field{p}' for g,p,_ in ann[ix]];cells[seen]=[f'{g}_field{p}_cell{c}' for g,p,c in ann[ix]]
        if len(set(cells[seen]))!=sum(seen):raise ValueError('Nonunique original cell')
        error=before[seen]-original[mapping[seen]];bound=float(np.ptp(error,axis=1).max());out=folder/'harvard_wt_fields.npz';save_npz(out,dict(ids=x['ids'],fields=fields,cells=cells,original_row=np.where(seen,source_rows[np.maximum(mapping,0)],-1)))
    save_json(folder/'harvard_wt_fields.json',dict(earlier=digest(packet),original=digest(mat),output=digest(out),cells=len(seen),unique_matches=int(sum(seen)),assayed_fields=np.unique(fields[seen]).tolist(),maximum_spread_native=bound,convention='Constant additive background offset, verified on all sixteen earlier p53 measurements. No later identities or fluorescence values used.'))


if __name__=='__main__':recover(Path(sys.argv[1]))
