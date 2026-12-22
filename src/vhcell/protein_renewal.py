"""Passive balanced protein-stock projection under independently specified renewal times."""
from hashlib import sha256
import json

import numpy as np
from scipy.integrate import solve_ivp


def load_reference_rates(path):
    """Bind the two identified protein half-times to the archived audit and exact accession join."""
    body = path.read_bytes()
    digest = sha256(body).hexdigest()
    if digest != '52785e6b2ab28c7a161d2cc288f48867babdca599f950eb582a44ba2c92d4d29':
        raise ValueError('Pulse-SILAC protein reference checksum changed')
    source = json.loads(body)
    if source['half_column_comparison'] != {'matched_accessions':9013,'A_exact':0,'B_exact':9013}:
        raise ValueError('Unresolved pulse-SILAC condition identity')
    rates = [(g,label,3600.*source['proteins'][g]['fit_blocks'][block]['half'])
             for g in ('EIF4EBP1','GRB2') for block,label in [('A','basal'),('B','transformed_sensitivity')]
             if source['proteins'][g]['fit_blocks'][block]['usable_time_scale']]
    if len(rates)!=4:
        raise ValueError('Missing qualified reference fit')
    return rates,digest


def source_birth(state, species, laws):
    """Return native reaction extents in nanomoles per source second."""
    free = state[species.index('EIF4E')]
    return {g:law['kappa']*state[species.index(law['mRNA'])]*free/(law['Km']+free)*law['source_volume_L']
            for g,law in laws.items()}


def project_renewal(signal, species, laws, rates, basal, start, seconds):
    """Synthesis is balanced at the original basal stock and follows the native fractional birth response."""
    seconds, start = np.asarray(seconds,dtype=float), np.asarray(start,dtype=float)
    decay = np.array([np.log(2.)/half for _,_,half in rates])
    if (len(seconds)<2 or seconds[0]!=0 or np.any(np.diff(seconds)<=0) or not np.isfinite(seconds).all()
            or start.shape!=decay.shape or np.any(start<=0) or not np.isfinite(start).all()
            or np.any(decay<=0) or not np.isfinite(decay).all() or
            any(not np.isfinite(basal[g]) or basal[g]<=0 for g,_,_ in rates)):
        raise ValueError('Expected positive protein stocks, basal synthesis and half-times on a finite increasing grid')
    def derivative(t, stock):
        synthesis = source_birth(signal.sol(t),species,laws)
        normalized = np.array([synthesis[g]/basal[g] for g,_,_ in rates])
        if np.any(normalized<0) or not np.isfinite(normalized).all():
            raise ValueError('Invalid protein renewal forcing')
        return decay*(normalized-stock)
    solution = solve_ivp(derivative,(0.,seconds[-1]),start,method='DOP853',t_eval=seconds,
                         rtol=1e-10,atol=1e-12,max_step=min(120.,seconds[-1]))
    if not solution.success or solution.t[-1]!=seconds[-1] or np.any(solution.y<=0):
        raise ValueError('Incomplete protein renewal projection')
    return solution.y
