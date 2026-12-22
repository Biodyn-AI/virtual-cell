"""Independently integrate the RNA stock equations and reconstruct Carrera errors from whole matrices."""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from review_carrera_rna import (RESULTS, RUNS, TITLES, design_contrasts, document, load_matrix,
                                losses, median_log_scales, verify_metric)
from score_flat90_transfer import save, sha

PIN='ffbd23402af311069567a532cd6be0b56725fd3f0c9d21ea3d5696f9100e6d1a'
PATH=RESULTS/'multistudy_rna_pulse_freeze.json.gz'


def integrated_stock(halves, amplitudes, pulse, clock):
    times=np.asarray(clock,dtype=float)
    k=np.log(2.)/np.asarray(halves,dtype=float)
    inputs=2.**np.asarray(amplitudes,dtype=float)
    if not (times[0]==0 and np.all(np.diff(times)>0) and 0<pulse<=times[-1] and
            np.isfinite(k).all() and (k>0).all() and inputs.shape==k.shape):
        raise ValueError('Invalid RNA synthesis pulse or time grid')
    states=np.empty((len(k),len(times)))
    state=np.ones(len(k))
    # Restart the ODE at the discontinuity even when no experimental sample is taken there.
    for left,right,target in [(0.,pulse,inputs),(pulse,times[-1],np.ones(len(k)))]:
        if left==right:
            continue
        sim=solve_ivp(lambda t,y:k*(target-y),(left,right),state,method='DOP853',
                      rtol=1e-12,atol=1e-14,max_step=10.,dense_output=True)
        if not sim.success:
            raise ValueError(sim.message)
        inside=(times>=left)&(times<=right)
        states[:,inside]=sim.sol(times[inside])
        state=sim.y[:,-1]
    return states


def replay():
    m=document(PATH,PIN)
    genes=sorted(m['half_minutes'])
    h=[m['half_minutes'][g] for g in genes]
    arms={}
    differences={}
    for mode,boundary in [('pulse_60min',60.),('sustained_180min',180.)]:
        a=[m['fits'][mode][g]['log2_synthesis'] for g in genes]
        numerical=np.log2(integrated_stock(h,a,boundary,m['minutes']))
        original=np.array([m['forecasts'][mode][g] for g in genes])
        err=float(abs(numerical-original).max())
        if err>2e-10:
            raise ValueError('Independent RNA mass balance does not match the frozen forecast')
        arms[mode]=original
        differences[mode]=err
    parent=document(RESULTS/'flat90_nuclear_proxy_parent.json.gz',m['sha256']['flat90_nuclear_proxy_parent.json.gz'])
    arms['parent']=np.log2([parent['genes'][g]['mature_fold'] for g in genes])
    arms['constant']=np.zeros_like(arms['parent'])
    return genes,arms,differences


def verify_matrices(folder, genes, arms):
    spec=document(RESULTS/'flat90_gupta_stock_freeze.json')
    manifest=document(folder/'gene-matrix-manifest.json')
    if (manifest['accessions']!=RUNS or manifest['titles']!=TITLES or
        manifest['index_metadata_sha256']!=spec['sha256_index_metadata'] or set(manifest['library_abundance_sha256'])!=set(RUNS)):
        raise ValueError('Incomplete or incompatible independent study')
    mats={}
    for key,filename in [('estimated_counts','estimated_fragment_counts.tsv.gz'),('primary','transcript_summed_TPM.tsv.gz')]:
        path=folder/filename
        if sha(path)!=manifest['table_sha256'][filename]:
            raise ValueError('Independent RNA matrix checksum mismatch')
        mats[key]=load_matrix(path)
    ids,counts=mats['estimated_counts']
    ids_tpm,tpm=mats['primary']
    if ids!=ids_tpm or len(ids)!=manifest['genes']:
        raise ValueError('Full gene identities disagree')
    index={g:i for i,g in enumerate(ids)}
    lookup=[index[spec['target_ids'][g]] for g in genes]
    eligible=counts[lookup].min(axis=1)>=10
    sets={'all':eligible,'persistent':eligible & np.isin(genes,spec['repeat_misses'])}
    official_path=RESULTS/'multistudy_rna_pulse_carrera.json.gz'
    official=document(official_path)['summary']
    reviewed=0
    previews={}
    for method,values,scales in [('primary',tpm,median_log_scales(tpm)),('estimated_counts',counts,median_log_scales(counts)),
                                 ('unscaled_TPM',tpm,np.ones(12))]:
        curves=design_contrasts(values[lookup],scales)
        for guide,y in curves.items():
            for panel,mask in sets.items():
                for arm,predict in arms.items():
                    calc=losses(y[mask,1:],predict[mask,1:])
                    verify_metric(calc,official[method][guide][panel][arm])
                    reviewed+=1
                    if method=='primary' and guide=='guide_balanced':
                        previews.setdefault(panel,{})[arm]=calc
    return dict(score_sha256=sha(official_path),complete_genes=len(ids),panel_summaries_checked=reviewed,
                matrix_sha256=manifest['table_sha256'],guide_balanced_primary=previews)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--matrices',type=Path)
    args=cli.parse_args()
    genes,arms,diffs=replay()
    summary=dict(genes=len(genes),times=[0,30,90,180],max_log2_difference=diffs,forecast_sha256=PIN)
    if args.matrices:
        summary.update(verify_matrices(args.matrices,genes,arms))
        save(RESULTS/'multistudy_rna_pulse_carrera_review.json',summary)
    else:
        save(RESULTS/'multistudy_rna_pulse_ode_review.json',summary)
