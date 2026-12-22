"""Condition the unchanged minute glycolysis reactions on finite medium exchange."""
import math

import numpy as np
from scipy.integrate import solve_ivp

from . import glycolysis_minute_reference_v1 as core

STATES = core.STATE_NAMES
G,L = STATES.index("Glucose_media"),STATES.index("Lactate_media")
PHI = 175000 * 5.25e-9  # cells per mL times mL per modeled cytosol
STOCKS = ("ATP","ADP","AMP","G6P","F6P","F16BP","ThreePG","PEP","Lactate")
METERS = ("glucose_uptake","lactate_release","growth_provision")
TOLERANCES = {"standard":(1e-8,1e-11),"tight":(1e-10,1e-13)}
# No stoichiometric changes to any original reaction.
COLUMNS = tuple(tuple((r,c) for r,c in zip(core.RATE_NAMES,row) if c)
                for row in core.STOICHIOMETRY)


def coefficients(labels):
    out = np.zeros(27)
    for name in labels.split():
        out[STATES.index(name)] += 1
    return out


POOLS = np.stack([coefficients(labels) for labels in (
    "ATP ADP AMP", "NAD NADH", "NTP NDP", "Creatine Phosphocreatine",
    "G6P F6P F16BP F16BP GAP DHAP BPG BPG ThreePG TwoPG PEP ATP ATP ATP ADP ADP AMP Phosphate")])
CARBON = (coefficients("Glucose G6P F6P F16BP")
          + .5*coefficients("GAP DHAP BPG ThreePG TwoPG PEP Pyruvate Lactate"))


def density(phi0,growth,minutes):
    return phi0*np.exp(minutes*(growth/60.))


def capacity(pmol):
    """pmol per minute per 1,000 cells into M/min for a 5.25 pL cell."""
    if not math.isfinite(pmol) or pmol <= 0.:
        raise ValueError("Invalid throughput")
    return pmol/5250.


def glucose_requirement(pmol,growth,minutes):
    """mM fresh glucose for an ideal two-ATP yield at the supplied target."""
    integral = minutes if growth == 0. else np.expm1(growth*minutes/60.)*60./growth
    return 1000*capacity(pmol)*.5*PHI*integral


def start(glucose,lactate):
    x = np.r_[list(core.nominal_initial_state().values()),0.,0.,0.]
    x[[G,L]] = glucose,lactate
    if not np.isfinite(x).all() or np.any(x<0):
        raise ValueError("Invalid starting concentrations")
    return x


def environment(params,phi0,growth,exchange):
    """Signed exchange meters run even with a clamped external concentration."""
    if not (math.isfinite(phi0) and math.isfinite(growth) and phi0>=0 and growth>=0):
        raise ValueError("Invalid exposure")
    def rhs(t,x):
        rates = core.rates(dict(zip(STATES,map(float,x[:27]),strict=True)),params)
        dx = np.empty(30)
        for i,col in enumerate(COLUMNS):
            dx[i] = math.fsum(c*rates[k] for k,c in col)
        phi = density(phi0,growth,t)
        dx[27] = phi*rates["GLUT"]
        dx[28] = phi*rates["MCT"]
        dx[29] = phi*growth/60.*(CARBON@x[:27])
        if exchange[0]:
            dx[G] = -dx[27]
        if exchange[1]:
            dx[L] = dx[28]
        return dx
    return rhs


def balances(x,phi,exchange):
    """Expose the growth term rather than treating copied cell mass as a flux."""
    original = x[:,:27]
    pools = original @ POOLS.T
    six = phi*(original@CARBON)
    dx = x-x[0]
    residuals = dict(
        pools=pools-pools[0], glucose=dx[:,G]+exchange[0]*dx[:,27],
        lactate=dx[:,L]-exchange[1]*dx[:,28],
        carbon=six-six[0]-dx[:,27]+.5*dx[:,28]-dx[:,29])
    maxima = {k:float(np.max(abs(v))) for k,v in residuals.items()}
    if not all(v<1e-9 for v in maxima.values()):
        raise ArithmeticError(f"Pool or exchange drift {maxima}")
    return maxima


def reduce(fun,initial):
    """Omit only the three invariant effectors from implicit solver trial steps."""
    if STATES[24:]!=("F26BP","Citrate","Phenylalanine") or np.any(core.STOICHIOMETRY[24:]):
        raise ValueError("Unexpected effector rows")
    active = np.r_[0:24,27:30]
    def expand(x):
        complete = initial.copy()
        complete[active] = x
        return complete
    def rhs(t,x):
        return fun(t,expand(x))[active]
    return rhs,expand,active


def solve(initial,params,phi0,growth,exchange,minutes,grade):
    minutes = np.asarray(minutes,float)
    if (len(minutes)<2 or minutes[0]!=0 or np.any(np.diff(minutes)<=0)
            or not np.isfinite(minutes).all()):
        raise ValueError("Invalid time grid")
    fun,expand,active = reduce(environment(params,phi0,growth,exchange),initial)

    def positive_jac(t,x):
        # Forward at zero as well as in the interior. Meters never affect rates.
        f = fun(t,x)
        jac = np.zeros((len(x),len(x)))
        for i in range(24):
            higher = x.copy()
            higher[i] += np.sqrt(np.finfo(float).eps)*max(abs(x[i]),1e-7)
            jac[:,i] = (fun(t,higher)-f)/(higher[i]-x[i])
        return jac

    rtol,atol = TOLERANCES[grade]
    sol = solve_ivp(fun,(0.,minutes[-1]),initial[active],method="BDF",jac=positive_jac,
                    rtol=rtol,atol=atol,first_step=1e-8,t_eval=minutes)
    if not sol.success or not np.array_equal(sol.t,minutes):
        raise ArithmeticError(f"Incomplete integration at {sol.t[-1]} min: {sol.message}")
    x = np.stack([expand(row) for row in sol.y.T])
    if not np.isfinite(x).all() or np.min(x[:,:27])<0.:
        raise ArithmeticError("Invalid concentrations")
    phi = density(phi0,growth,minutes)
    errors = balances(x,phi,exchange)
    rates = np.asarray([list(core.rates(dict(zip(STATES,map(float,row[:27]))),params).values())
                        for row in x])
    return dict(minutes=minutes,volume_ratio=phi,states=x[:,:27],meters=x[:,27:],
                rates=rates,exchange=np.asarray(exchange,bool),
                residuals=errors,steps=dict(nfev=sol.nfev,njev=sol.njev,nlu=sol.nlu))


def contrast(treated,vehicle):
    """Free concentration ratio conditional on an unchanged observation scale."""
    pos = [STATES.index(name) for name in STOCKS]
    if np.min(treated[pos])<=0 or np.min(vehicle[pos])<=0:
        raise ValueError("No logarithm of zero stock")
    bound = ((POOLS[-1]-POOLS[0])@treated)/(2*vehicle[STATES.index("F16BP")])
    fold = np.log2(treated[pos]/vehicle[pos])
    return dict(log2=dict(zip(STOCKS,fold.tolist(),strict=True)),fbp_fold_limit=float(bound))
