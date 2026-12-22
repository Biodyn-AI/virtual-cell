"""Array-only diagnostics for the pinned UPR engineering experiment.

This module never imports an engine or evaluates a source reaction. Domain
quantities below are literal operands, without clipping or stabilized rewrites.
"""
import hashlib
import io
import os
import math
from pathlib import Path
import numpy as np

FREE_ALIASES=('UFP','BiP','IRE1','PERK','ATF6','BCL2','BH3','BAXm')
STRICT_INPUTS=(*FREE_ALIASES,'EMM_St','EMM_Et','fGK_v','fGK_u')
CRITERIA={'standard_rtol':1e-7,'standard_atol':1e-10,'tight_rtol':1e-9,'tight_atol':1e-12,
    'maximum_num_steps':100000,'negative_allowance':1e-9,'state_atol':1e-7,'state_rtol':1e-5,
    'assignment_atol':1e-7,'assignment_rtol':1e-5,'rate_atol':1e-8,'rate_rtol':1e-4}


def json_safe(value):
    """Keep failed diagnostics serializable; never replace the raw arrays."""
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if isinstance(value,(float,np.floating)) and not math.isfinite(value):return str(float(value))
    if isinstance(value,np.generic):return value.item()
    return value


def save_raw(path,values,maximum_bytes=1048576):
    """Losslessly save bounded returned numeric arrays before shape checks.

    Reject unsupported/oversize returns explicitly; never claim those were
    preserved. Count the parent directory and allocated blocks before writing.
    """
    path=Path(path)
    if path.exists() or path.is_symlink():raise FileExistsError(path)
    if not isinstance(values,np.ndarray) or values.dtype.kind not in 'biufc':raise ValueError('Non-object numeric array required for raw preservation')
    if values.nbytes>maximum_bytes:raise ValueError('Returned array exceeds private cap; not preserved')
    stream=io.BytesIO();np.save(stream,values,allow_pickle=False);body=stream.getvalue()
    paths=[path.parent,*path.parent.rglob('*')]
    if any(p.is_symlink() for p in paths):raise ValueError('Journal symlink forbidden')
    logical=sum(p.stat().st_size for p in paths);allocated=sum(p.stat().st_blocks*512 for p in paths)
    block=max(4096,os.statvfs(path.parent).f_frsize)
    if max(logical+len(body)+block,allocated+((len(body)+block-1)//block)*block+block)>maximum_bytes:raise ValueError('Returned array/header/directory would exceed private cap; not preserved')
    with path.open('xb') as stream:stream.write(body)
    return {'shape':list(values.shape),'dtype':values.dtype.str,'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest()}


def returned_values(raw,grid,columns):
    """Validate only after journaling the complete engine return, including time."""
    grid=np.asarray(grid,dtype=np.float64)
    if raw.dtype!=np.float64 or raw.shape!=(len(grid),columns+1) or not np.isfinite(raw).all():raise ValueError('Exact finite returned shape/dtype required')
    if not np.array_equal(raw[:,0].copy().view(np.uint64),grid.view(np.uint64)):raise ValueError('Returned times differ from registered grid')
    return raw[:,1:]


def describe(values,lower=0,strict=False):
    values=np.asarray(values,dtype=float)
    if not values.size:return {'passed':True,'minimum':None,'negative_count':0,'nonfinite_count':0}
    finite=np.isfinite(values)
    return {'passed':bool(finite.all() and (np.all(values>lower) if strict else np.all(values>=lower))),
        'minimum':float(np.min(values)),'negative_count':int(np.count_nonzero(values<0)),
        'nonfinite_count':int(np.count_nonzero(~finite))}


def domains(values,profile):
    names=profile['species']+profile['assignments'];p=profile['parameters']
    q={n:values[:,i] for i,n in enumerate(names)}
    st=q['mXbp1u'];et=.5*p['n']*q['IRE1A'];km=p['krcSplice']
    v=p['kphos']*.5*p['n']*q['PERKA'];u=p['kdephos']*(q['GADD34']+p['CReP'])
    j=p['J']/p['eIF2aT'];k=p['K']/p['eIF2aT'];active=~((v==0)&(u==0))
    with np.errstate(all='ignore'):
        emm=(st+et+km)**2-4*st*et
        gamma=(v-u)+v*j+u*k;gk=gamma**2-4*(v-u)*u*k
        # Inactive source piecewise branches are not evaluated, even in tests.
        denominator=np.full(len(values),np.nan);valid=active&(gk>=0)
        denominator[valid]=gamma[valid]+np.sqrt(gk[valid])
        ds={'eIF2aT':np.array([p['eIF2aT']]),'kATF4':np.array([p['kATF4']]),
            'PERK_deactivation':1+p['extPERK']*q['UFP'],'WFS1':p['krcWFS']+q['ATF6p50'],
            'XBP1':p['krcXU']+p['basalXBP']+p['kmAtfsXBP']*q['ATF6p50'],
            'BiP':p['krcBiP']+p['basalBiP']+p['kmXbp']*q['Xbp1s']+p['kmAtfsBiP']*q['ATF6p50'],
            'ATF4':1+(q['eIF2a']/p['kATF4'])**p['nh'],
            'CHOP':p['krcCHOP']+p['kmAtff']*q['ATF4']+p['kmAtfs']*q['ATF6p50'],
            'GADD34':p['krcGADD34']+p['kmChop']*q['CHOP'],'BCL2':1+p['kmbc']*q['CHOP'],
            'fGK_active':denominator[active]}
    inputs={**{n:q[n] for n in FREE_ALIASES},'EMM_St':st,'EMM_Et':et,'fGK_v':v,'fGK_u':u}
    strict={n:describe(inputs[n]) for n in STRICT_INPUTS}
    denoms={n:describe(a,strict=True) for n,a in ds.items()}
    radicals={'EMM':describe(emm),'fGK_active':describe(gk[active])}
    fraction=q['eIF2a']/p['eIF2aT']
    return {'passed':all(r['passed'] for r in [*strict.values(),*denoms.values(),*radicals.values()]),
        'strict_inputs':strict,'denominators':{'passed':all(x['passed'] for x in denoms.values()),'details':denoms},
        'radicands':radicals,'fGK_zero_zero_samples':int(np.count_nonzero(~active)),
        'exact_active_fraction_domain':bool(np.all((fraction>=0)&(fraction<=1))),
        'active_fraction_minimum':float(np.min(fraction)),'active_fraction_maximum':float(np.max(fraction))}


def assess(values,profile,expected_rows=101):
    values=np.asarray(values);ns=len(profile['species']);na=len(profile['assignments']);nr=len(profile['reactions'])
    if values.dtype!=np.float64 or values.shape!=(expected_rows,ns+na+nr) or not np.isfinite(values).all():raise ValueError('Complete finite journal array required')
    state=describe(values[:,:ns],-CRITERIA['negative_allowance'])
    free=describe(values[:,[ns+profile['assignments'].index(n) for n in FREE_ALIASES]],-CRITERIA['negative_allowance'])
    rates=describe(values[:,ns+na:],-CRITERIA['negative_allowance'])
    d=domains(values,profile);fraction_ok=d['active_fraction_minimum']>=-1e-9 and d['active_fraction_maximum']<=1+1e-9
    engineering=all(x['passed'] for x in [state,free,rates]) and fraction_ok
    return {'passed':engineering and d['passed'],'engineering_passed':engineering,'domain_passed':d['passed'],
        'states':state,'free_aliases':free,'rates':rates,'domains':d,
        'exact_nonnegative_states':bool(np.all(values[:,:ns]>=0)),
        'exact_nonnegative_free_aliases':bool(np.all(values[:,[ns+profile['assignments'].index(n) for n in FREE_ALIASES]]>=0)),
        'exact_nonnegative_rates':bool(np.all(values[:,ns+na:]>=0))}


def compare(standard,tight,profile):
    a=np.asarray(standard);b=np.asarray(tight)
    ns=len(profile['species']);na=len(profile['assignments']);nr=len(profile['reactions'])
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=ns+na+nr or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Same complete finite arrays required')
    groups={};offset=0
    for label,names in [('state',profile['species']),('assignment',profile['assignments']),('rate',profile['reactions'])]:
        x=a[:,offset:offset+len(names)];y=b[:,offset:offset+len(names)]
        error=np.abs(x-y)/(CRITERIA[label+'_atol']+CRITERIA[label+'_rtol']*np.maximum(np.abs(x),np.abs(y)))
        where=np.unravel_index(np.argmax(error),error.shape)
        groups[label]={'passed':bool(np.max(error)<=1),'maximum_normalized_error':float(np.max(error)),
            'worst_time_index':int(where[0]),'worst_id':names[where[1]]}
        offset+=len(names)
    return {'passed':all(x['passed'] for x in groups.values()),'groups':groups}
