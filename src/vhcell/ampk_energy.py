"""Derived closed ENERGY8 equations; literal source coordinates, no new feedback."""
import math

STATES=('AMP','ADP','ATP','PCr','U','Bm','Bd','Bt')
FLUXES=('bAMP','bADP','bATP','Jgly','Jhydro','JAK','Joxphos','JCK')
GROUPS=((0,),(1,),(2,),(3,),(9,10),(11,14),(12,15),(13,16))
BINDING=('kOnAMP','kOffAMP','kOnADP','kOffADP','kOnATP','kOffATP')
METABOLISM=('kGly','kHydro','VforAK','KeqAK','kmm','kmd','kmt',
    'VmaxOxPhos','Kadp','n','VforCK','Kb','Kia','Kib','Kiq','Kp','KeqCK','TCr')
MATRIX=((-1,0,0,0,0,-1,0,0),(0,-1,0,-1,1,2,-1,1),
    (0,0,-1,1,-1,-1,1,-1),(0,0,0,0,0,0,0,1),
    (-1,-1,-1,0,0,0,0,0),(1,0,0,0,0,0,0,0),
    (0,1,0,0,0,0,0,0),(0,0,1,0,0,0,0,0))


def project(native):
    """L8 projection in the exact19-state source order; calcium maps to zero."""
    if len(native)!=19 or not all(math.isfinite(float(x)) for x in native):
        raise ValueError('Finite19-state native vector required')
    return [sum(float(native[j]) for j in group) for group in GROUPS]


def fluxes(state,binding,metabolism):
    """Return eight signed rates and source-signed positive/negative terms.

    AK/CK net numerators retain the original division order. Their directional
    quotients can differ at floating roundoff, so callers use gross scales.
    No clipping or physical-unit conversion occurs. Strict ADP>=0 is required
    for the source's noninteger oxphos exponent, including solver trial states.
    """
    if len(state)!=8 or not all(math.isfinite(float(x)) for x in state):
        raise ValueError('Finite8-state vector required')
    if (set(binding)!=set(BINDING) or set(metabolism)!=set(METABOLISM)
            or any(not math.isfinite(float(x)) or x<=0 for x in list(binding.values())+list(metabolism.values()))):
        raise ValueError('Exact positive finite binding/metabolism parameters required')
    AMP,ADP,ATP,PCr,U,Bm,Bd,Bt=map(float,state)
    if ADP<0:raise ValueError('Negative ADP is outside the real source power domain')
    b=binding;m=metabolism
    positive=[b['kOnAMP']*AMP*U,b['kOnADP']*ADP*U,b['kOnATP']*ATP*U]
    negative=[b['kOffAMP']*Bm,b['kOffADP']*Bd,b['kOffATP']*Bt]
    gly=m['kGly']*ADP;hydro=m['kHydro']*ATP
    reverse_AK=m['VforAK']*m['kmd']**2/(m['KeqAK']*m['kmt']*m['kmm'])
    ak_for=m['VforAK']*ATP*AMP/(m['kmt']*m['kmm'])
    ak_rev=reverse_AK*ADP**2/m['kmd']**2
    den_ak=1+ATP/m['kmt']+AMP/m['kmm']+ATP*AMP/(m['kmt']*m['kmm'])+2*ADP/m['kmd']+ADP**2/m['kmd']**2
    activity=(ADP/m['Kadp'])**m['n']
    ox=m['VmaxOxPhos']*activity/(1+activity)
    reverse_CK=m['VforCK']*m['Kiq']*m['Kp']/(m['KeqCK']*m['Kia']*m['Kb'])
    ck_for=m['VforCK']*ADP*PCr/(m['Kia']*m['Kb'])
    ck_rev=reverse_CK*ATP*(m['TCr']-PCr)/(m['Kiq']*m['Kp'])
    den_ck=1+ADP/m['Kia']+PCr/m['Kib']+ATP/m['Kiq']+ADP*PCr/(m['Kia']*m['Kb'])+(m['TCr']-PCr)*ATP/(m['Kiq']*m['Kp'])
    positive += [gly,hydro,ak_for/den_ak,ox,ck_rev/den_ck]
    negative += [0.,0.,ak_rev/den_ak,0.,ck_for/den_ck]
    net=[positive[i]-negative[i] for i in range(3)]+[gly,hydro,(ak_for-ak_rev)/den_ak,ox,(ck_rev-ck_for)/den_ck]
    if not all(math.isfinite(x) for row in [net,positive,negative] for x in row):
        raise ValueError('Nonfinite source-coordinate rate')
    return net,positive,negative


def rhs(time,state,binding,metabolism):
    """Autonomous source-derived balance; time is accepted by solve_ivp."""
    a,d,t,g,h,ak,ox,ck=fluxes(state,binding,metabolism)[0]
    return [-a-ak,-d-g+h+2*ak-ox+ck,-t+g-h-ak+ox-ck,ck,
            -a-d-t,a,d,t]
