"""Pure processed-artifact arithmetic; callers own access and forecast seals.

No biological units or reporter orientation are assigned. Reader means use
fixed wells; counts validate estimability, never weight frame/well averages.
"""
import math
from numbers import Integral,Real
import numpy as np

TREATMENTS=('Imaging Media','EGF0.01ng/ml','EGF0.03164ng/ml','EGF0.1ng/ml',
    'EGF0.3164ng/ml','EGF1ng/ml','EGF3.164ng/ml','EGF10ng/ml','EGF31.64ng/ml')
FRAMES=tuple(range(20,42))
CLOCKS=(30,31)
SHAPE=(8,11)


def _numbers(values,shape):
    array=np.asarray(values)
    if array.dtype.kind not in 'iuf' or array.shape!=shape or not np.isfinite(array).all():
        raise ValueError('Expected finite numeric array with shape '+str(shape))
    return array.astype(float,copy=False)


def _clock(clock):
    if isinstance(clock,bool) or not isinstance(clock,Integral) or clock not in CLOCKS:
        raise ValueError('Clock must be frame30 or31')
    return int(clock)


def _cases(native_cases):
    checked={}
    for key,values in native_cases.items():
        if not isinstance(key,tuple) or len(key)!=2 or not isinstance(key[0],str) or not key[0]:
            raise ValueError('Cases require (initializer,clock) keys')
        initializer,clock=key;checked[initializer,_clock(clock)]=_numbers(values,SHAPE)
    initializers={key[0] for key in checked}
    if len(initializers)!=2 or set(checked)!={(i,c) for i in initializers for c in CLOCKS}:
        raise ValueError('Require the full two-initializer/two-clock Cartesian set')
    return checked


def _by_clock(effects):
    if set(effects)!=set(CLOCKS):raise ValueError('Both clock observations required')
    return {_clock(c):_numbers(v,SHAPE) for c,v in effects.items()}


def _sum(values):
    try:total=math.fsum(values)
    except (ValueError,OverflowError):raise ValueError('Nonfinite arithmetic') from None
    if not math.isfinite(total):raise ValueError('Nonfinite arithmetic')
    return total


def contrast_wells(means,counts,metadata,clock):
    """One replicate: framewise available-cell means -> equal-well contrasts.

    Reader supplies all frozen wells. Missing cells affect counts, not the well
    population. Each of the22 well-frames needs at least one observation.
    """
    clock=_clock(clock);means=np.asarray(means)
    if means.ndim!=2:raise ValueError('Well means must be two dimensional')
    means=_numbers(means,(means.shape[0],22));counts=np.asarray(counts)
    if counts.shape!=means.shape or counts.dtype.kind not in 'iu' or np.any(counts<=0):
        raise ValueError('Every selected well-frame needs a positive integer count')
    metadata=list(metadata)
    if len(metadata)!=len(means):raise ValueError('Well metadata shape mismatch')
    replicates=set();seen=set();groups={t:[] for t in TREATMENTS}
    for index,(replicate,well,treatment) in enumerate(metadata):
        if (isinstance(replicate,bool) or not isinstance(replicate,Integral) or replicate not in (1,2,3)
            or isinstance(well,bool) or not isinstance(well,Integral) or well<=0 or treatment not in groups):
            raise ValueError('Invalid frozen well metadata')
        key=(int(replicate),int(well))
        if key in seen:raise ValueError('Duplicate well or inconsistent well treatment')
        seen.add(key);replicates.add(int(replicate));groups[treatment].append(index)
    if len(replicates)!=1 or any(not rows for rows in groups.values()):
        raise ValueError('One replicate with all nine conditions required')
    start=clock-20
    with np.errstate(over='ignore',invalid='ignore'):
        baseline=means[:,:10].mean(axis=1)
        changes=means[:,start:start+11]-baseline[:,None]
        conditions=np.array([changes[groups[t]].mean(axis=0) for t in TREATMENTS])
    conditions=_numbers(conditions,(9,11));media=conditions[0].copy()
    with np.errstate(over='ignore',invalid='ignore'):effects=conditions[1:]-media
    return {'replicate':next(iter(replicates)),'clock':clock,'conditions':conditions,
        'media':media,'effects':_numbers(effects,SHAPE),
        'well_counts':np.array([len(groups[t]) for t in TREATMENTS],dtype=int)}


def fit_day1_gain(native_cases,day1_effects_clock31,primary_initializer):
    """Fit one signed zero-intercept OLS gain; only the primary clock31 enters.

    Caller guarantees day1 provenance. All88 pairs have equal weight;
    sensitivity cases never affect this fit or receive their own gain.
    """
    cases=_cases(native_cases);primary=(primary_initializer,31)
    if primary not in cases:raise ValueError('Primary initializer not registered')
    x=cases[primary];y=_numbers(day1_effects_clock31,SHAPE)
    denominator=_sum(float(a)*float(a) for a in x.flat)
    if denominator==0:raise ValueError('Nonzero primary forecast required')
    gain=_sum(float(a)*float(b) for a,b in zip(x.flat,y.flat))/denominator
    if not math.isfinite(gain):raise ValueError('Nonfinite gain')
    return gain


def _mae(predicted,observed):
    with np.errstate(over='ignore',invalid='ignore'):errors=abs(predicted-observed)
    errors=_numbers(errors,SHAPE)
    dose=[_sum(map(float,row))/11 for row in errors]
    squared=_sum(float(error)*float(error) for error in errors.flat)
    return {'mae':_sum(map(float,errors.flat))/88,'rmse':math.sqrt(squared/88),'dose_mae':dose}


def score_day(gain,native_cases,observed_by_clock,day1_by_clock):
    """Score one evaluation day separately, using the unchanged sealed gain."""
    if isinstance(gain,bool) or not isinstance(gain,Real) or not math.isfinite(gain):
        raise ValueError('Finite numeric gain required')
    cases=_cases(native_cases);observed=_by_clock(observed_by_clock);day1=_by_clock(day1_by_clock)
    model={}
    for (initializer,clock),native in cases.items():
        with np.errstate(over='ignore',invalid='ignore'):prediction=gain*native
        model.setdefault(initializer,{})[clock]=_mae(prediction,observed[clock])
    return {'model':model,'zero':{c:_mae(np.zeros(SHAPE),observed[c]) for c in CLOCKS},
        'day1_transfer':{c:_mae(day1[c],observed[c]) for c in CLOCKS}}
