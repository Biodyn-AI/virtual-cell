"""Same native amount/BDF path, with one preregistered RNA tolerance override."""
import numpy as np
from scipy.integrate import solve_ivp

from vhcell.expression_events import NativeBirthEvents
from vhcell.expression_amounts import AmountCoordinates,AmountRHS,coordinates_from_sbml
from vhcell.signaling_sparse import BoundedSparseJacobian


def native_tolerances(coordinates,positive_tail):
    """Lower only m_SPRY2; verify the fixed floor resolves its proven TCoff tail."""
    if not np.isfinite(positive_tail) or positive_tail<=0 or 1e-18>positive_tail/1000:
        raise ValueError('The fixed1e-18nM tolerance must be <=positive RNA tail/1000')
    if coordinates.species.count('m_SPRY2')!=1:raise ValueError('One exact SPRY2 RNA coordinate required')
    values=np.full(len(coordinates.species),1e-12)
    values[coordinates.species.index('m_SPRY2')]=1e-18
    return values


def simulate_spry2_events(sbml,initial_concentrations,times,events,*,rtol,positive_tail):
    """Reuse old RHS, amount map, Jacobian and BDF checks without editing them.

    Compared with simulate_birth_events, only the m_SPRY2 absolute tolerance is
    lowered before the existing diagonal amount map. No state is clipped, no
    RNA is analytically substituted, and all original equations are evaluated.
    """
    times=np.asarray(times,dtype=float)
    if (times.ndim!=1 or not 2<=len(times)<=1001 or times[0]!=0 or not np.all(np.isfinite(times))
            or not np.all(np.diff(times)>0) or times[-1]>86400 or not np.isfinite(rtol) or not 0<rtol<=1e-5):
        raise ValueError('Bounded increasing source times and positive tolerance required')
    rhs=NativeBirthEvents(sbml,initial_concentrations,events);count=len(rhs.events)
    mrnas=[name for name in rhs.base.species if name.startswith('m_')]
    source=coordinates_from_sbml(sbml,rhs.base.species,rhs.base.initial_state,mrnas)
    coordinates=AmountCoordinates(rhs.species,[*source.compartments,*(['Cytoplasm']*count)],
        source.volumes,rhs.initial_state,mrnas,promoter_conservation_verified=True)
    amounts=AmountRHS(rhs,coordinates);native_jacobian=BoundedSparseJacobian(rhs)
    def jacobian(time,state):return coordinates.push_jacobian(native_jacobian(time,coordinates.decode(state)))
    absolute=native_tolerances(coordinates,positive_tail)
    solution=solve_ivp(amounts,(0,times[-1]),amounts.initial_state,t_eval=times,method='BDF',
        rtol=rtol,atol=coordinates.scaled_atol(absolute),jac=jacobian)
    if not solution.success or len(solution.t)!=len(times):
        raise RuntimeError('Native birth-observer integration failed: '+solution.message)
    concentrations=coordinates.decode(solution.y.T)
    rates=np.asarray([rhs(time,state)[-count:]*rhs.volume_litre*1e-9 for time,state in zip(times,concentrations)])
    cumulative=solution.y[-count:].T.copy()
    if (not np.all(np.isfinite(concentrations)) or np.min(concentrations[:,:-count]) < -1e-9
            or not np.all(np.isfinite(rates)) or np.any(rates<0) or not np.all(np.isfinite(cumulative))
            or np.any(np.diff(cumulative,axis=0)<-1e-28)):
        raise RuntimeError('Unchanged finite/nonnegative birth checks failed; no clipping')
    return {'times':times.copy(),'species':list(rhs.species),'events':rhs.events,
        'native_concentrations':concentrations,'cumulative_birth_mol':cumulative,'birth_rate_mol_s':rates,
        'volume_litre':rhs.volume_litre,'nfev':solution.nfev,'njev':solution.njev,'nlu':solution.nlu,
        'SPRY2_native_absolute_tolerance_nM':1e-18,'other_native_absolute_tolerance_nM':1e-12,
        'positive_TCoff_RNA_tail_nM':positive_tail}
