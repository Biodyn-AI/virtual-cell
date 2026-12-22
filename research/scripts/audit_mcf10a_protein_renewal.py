"""Reproduce the passive protein renewal trajectories by integrating their analytic exponential kernels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from fit_erk_rna_response import ROOT, background
from run_ieg_translation_demand import audit_laws
from simulate_ieg_translation_metabolism import EXTRA_REACTIONS
from vhcell.preincubation import preincubate, add_ligand_bolus
from vhcell.protein_renewal import load_reference_rates, source_birth
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS, BoundedSparseJacobian


def exponential_quadrature(dense,species,laws,rates,basal,initial,seconds,degree):
    """Evaluate the exact forced linear stock solution on each native signaling interval."""
    edges=np.union1d(dense.ts,seconds)
    if edges[0]!=seconds[0] or edges[-1]!=seconds[-1]:
        raise ValueError('Quadrature needs the complete native trajectory')
    nodes,weights=np.polynomial.legendre.leggauss(degree)
    starts,widths=edges[:-1],np.diff(edges)
    decay=np.array([np.log(2.)/h for _,_,h in rates])
    output=np.empty((len(edges),len(rates)))
    output[0]=initial
    for i in range(0,len(starts),32):
        step=widths[i:i+32]
        locations=starts[i:i+32,None]+step[:,None]*(nodes+1)/2
        values=dense(locations.ravel())
        observed=source_birth(values,species,laws)
        for j,width in enumerate(step):
            forcing=[observed[g].reshape(locations.shape)[j]/basal[g] for g,_,_ in rates]
            kernel=np.exp(-decay[:,None]*width*(1-nodes)/2)
            added=decay*width/2*((kernel*forcing)@weights)
            output[i+j+1]=output[i+j]*np.exp(-decay*width)+added
    return output[np.searchsorted(edges,seconds)].T


def audit(path):
    body=path.read_bytes()
    run=json.loads(body)
    model,identity=build_research_profile(background(),'flat90',ROOT/'results')
    rates,source=load_reference_rates(ROOT/'results/protein_renewal_reference.json')
    if (run['metabolic_times_minutes']!=[60.,1440.] or run['preparation']['minutes']!=1080
            or [c['dose_nM'] for c in run['cases']]!=[1.56,0.] or run['variant_sha256']!=identity['sbml_sha256']
            or run['protein_renewal']['reference_sha256']!=source):
        raise ValueError('Unexpected archived sampling, condition, or reference identity')
    rhs=ConcentrationRHS(model,dict.fromkeys(LIGANDS,0.))
    jac=BoundedSparseJacobian(rhs)
    laws=audit_laws(model,{g:EXTRA_REACTIONS[g] for g,_,_ in rates})
    basal=source_birth(rhs.initial_state,rhs.species,laws)
    pre=preincubate(rhs,1080*60,rtol=2e-12,atol=2e-15,dense_output=True)
    initial={d:exponential_quadrature(pre.sol,rhs.species,laws,rates,basal,np.ones(len(rates)),[0.,1080*60],d)[:,-1]
             for d in (4,8)}
    errors={}
    for case in run['cases']:
        dose=case['dose_nM']
        times=np.array(case['minutes'])*60.
        start=add_ligand_bolus(rhs.species,pre.y[:,-1],'E',dose)
        sol=solve_ivp(rhs,(0.,times[-1]),start,method='BDF',jac=jac,dense_output=True,rtol=2e-12,atol=2e-15)
        if not sol.success or sol.t[-1]!=times[-1]:
            raise ValueError('Renewal verification signal integration failed')
        low,high=[exponential_quadrature(sol.sol,rhs.species,laws,rates,basal,initial[d],times,d) for d in (4,8)]
        reported=np.array([case['protein_renewal'][g][label] for g,label,_ in rates])
        err=float(np.max(np.abs(reported/high-1.)))
        quadrature=float(np.max(np.abs(low/high-1.)))
        if not np.isfinite([err,quadrature]).all() or err>1e-6 or quadrature>1e-7:
            raise ValueError('Independent protein renewal quadrature differs from simulator')
        errors['EGF' if dose else 'vehicle']=dict(independent_relative_error=err,quadrature_error=quadrature,
                                                   standard_tight_error=case['renewal_max_standard_tight_relative_error'])
    handoff=json.loads((ROOT/'results/flat90_whole_protein_transfer.json').read_bytes())
    e,p=run['cases']
    prediction={g:{label:(np.array(e['protein_renewal'][g][label])/p['protein_renewal'][g][label]).tolist()
                   for gene,label,_ in rates if gene==g} for g in laws}
    scores={}
    for g in laws:
        obs=handoff['hours']['24']['McLean_TMT']['observed'][g]
        source_fold=handoff['hours']['24']['predictions']['flat90'][g]
        folds={'native':source_fold,'constant':1.,**{label:v[-1] for label,v in prediction[g].items()}}
        scores[g]=dict(observed_TMT=obs,forecasts=folds,absolute_log2_error={k:abs(np.log2(v/obs)) for k,v in folds.items()})
    return dict(source_run_sha256=sha256(body).hexdigest(),reference_sha256=source,profile_sha256=identity['sbml_sha256'],
                checked=errors,minutes=e['minutes'],EGF_over_vehicle=prediction,protein_transfer_24h=scores)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--run',type=Path,required=True)
    args.add_argument('--output',type=Path,required=True)
    options=args.parse_args()
    proof=audit(options.run)
    with options.output.open('x') as stream:
        json.dump(proof,stream,indent=2,allow_nan=False)
        stream.write('\n')
