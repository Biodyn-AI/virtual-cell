"""Carry an explicitly prepared source state into treated and control simulations."""
import numpy as np
from scipy.integrate import solve_ivp

from vhcell.signaling_sparse import BoundedSparseJacobian


def preincubate(rhs, duration_s, *, rtol, atol, sample_seconds=(), dense_output=False):
    """Integrate the supplied initial concentrations, preserving secreted and bound pools."""
    times = np.array([0., *sample_seconds, duration_s],dtype=float)
    if (not np.isfinite(times).all() or not (np.diff(times)>0).all()
            or not all(np.isfinite(v) and v>0 for v in (rtol,atol))):
        raise ValueError("Use finite positive preparation duration/tolerances and ordered internal samples")
    sol = solve_ivp(rhs,(0.,duration_s),rhs.initial_state.copy(),t_eval=times,method="BDF",
                    jac=BoundedSparseJacobian(rhs),rtol=rtol,atol=atol,dense_output=dense_output)
    if not sol.success or not np.array_equal(sol.t,times) or not np.isfinite(sol.y).all():
        raise ValueError("Preincubation failed: "+sol.message)
    return sol


def add_ligand_bolus(species, prepared_state, ligand, dose_nM):
    """Increment one free-ligand concentration without a medium exchange or clock advance."""
    state = np.array(prepared_state,dtype=float,copy=True)
    if (state.shape != (len(species),) or not np.isfinite(state).all()
            or species.count(ligand)!=1 or not np.isfinite(dose_nM) or dose_nM<0):
        raise ValueError("Invalid state, ligand identifier or bolus concentration")
    i = species.index(ligand)
    if state[i]<0 or not np.isfinite(state[i]+dose_nM):
        raise ValueError("Invalid prepared ligand concentration")
    state[i] += dose_nM
    return state
