"""Passive source-coordinate AMPK receiver with externally clamped nucleotides.

Derived equations: Nathaniel Linden/UCSD AMPK, rev1 commit below. The retained
upstream LICENSE is the GNU General Public License, version 3; this derivative
does not replace that notice or infer a later-version license grant. See
docs/AMPK_CLAMPED_RECEIVER_V1.md for exact source/notice identities and limits.

This is a new reservoir approximation, not the original closed energy model.
Every state and parameter is explicit. No physical scale, clock, reporter
calibration, default total, metabolic sink or energy feedback is supplied.
"""
import math


SOURCE_COMMIT='71513c063dee2e985c024099f44586be403dfc7d'
SOURCE_SHA256='10650c457a45027f4f5342d79567ea6293f8f655238bf2e62debdfa110a49ac0'
STATE_NAMES=('Ca','CaM','CaCaM','CaMKK','CaMKK_act','AMPK','pAMPK',
    'AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK','AMPKAR','pAMPKAR')
AMPK_STATES=('AMPK','pAMPK','AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK')
CLAMP_NAMES=('AMP','ADP','ATP')
PARAMETER_NAMES=('kOnAMP','kOffAMP','kOnADP','kOffADP','kOnATP','kOffATP',
    'kCaMKK','KmCaMKK','kLKB1','LKB1tot','KmLKB1','alphaLKB1',
    'kPP','PPtot','KmPP','alphaPP','kAMPK','KmAMPK','betaAMP',
    'kPP1','PP1tot','KmPP1','kOnCaM','kOffCaM','kPhosCaM','KmCaM','kDephosCaMKK')
POSITIVE_PARAMETERS=frozenset(('KmCaMKK','KmLKB1','alphaLKB1','KmPP','alphaPP','KmAMPK','KmPP1','KmCaM'))


def _validated(values,names,positive=frozenset()):
    """Require explicit exact-key dictionaries and finite builtin scalars."""
    if type(values) is not dict or set(values)!=set(names):
        raise ValueError('An explicit dictionary with exactly the declared names is required')
    checked={}
    for name in names:
        value=values[name]
        if type(value) not in (int,float):
            raise ValueError('Finite builtin int/float scalars are required; no implicit conversion')
        try:value=float(value)
        except (OverflowError,ValueError) as error:
            raise ValueError('Unrepresentable source-coordinate scalar') from error
        if not math.isfinite(value) or value<0 or (name in positive and value<=0):
            raise ValueError('Nonnegative values and strictly positive denominator factors are required')
        checked[name]=value
    return checked


def _divide(numerator,denominator):
    """Reject nonfinite intermediates rather than conceal them with a zero rate."""
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator<=0:
        raise ValueError('A finite regular source-rate quotient is required')
    value=numerator/denominator
    if not math.isfinite(value):raise ValueError('Unrepresentable source-rate quotient')
    return value


def rhs(state,clamped_adenylates,parameters):
    """Return only the 15 source-coordinate receiver derivatives.

    The clamps are prescribed reservoir values, not additional dynamic states.
    All 27 signaling parameters must be supplied in consistent source units;
    no conversion from M, seconds, minutes or a glycolytic trajectory occurs.
    Rate/total coefficients may be zero; the eight denominator factors must
    be positive. Inputs are never mutated and negative values are not clipped.
    """
    s=_validated(state,STATE_NAMES)
    a=_validated(clamped_adenylates,CLAMP_NAMES)
    p=_validated(parameters,PARAMETER_NAMES,POSITIVE_PARAMETERS)
    Ca,CaM,CaCaM,CaMKK,CaMKK_act,AMPK,pAMPK,AMP_AMPK,ADP_AMPK,ATP_AMPK,AMP_pAMPK,ADP_pAMPK,ATP_pAMPK,AMPKAR,pAMPKAR=(s[name] for name in STATE_NAMES)
    AMP,ADP,ATP=(a[name] for name in CLAMP_NAMES)
    try:
        J1=p['kOnAMP']*AMP*AMPK-p['kOffAMP']*AMP_AMPK
        J2=p['kOnADP']*ADP*AMPK-p['kOffADP']*ADP_AMPK
        J3=p['kOnATP']*ATP*AMPK-p['kOffATP']*ATP_AMPK
        J4=p['kOnAMP']*AMP*pAMPK-p['kOffAMP']*AMP_pAMPK
        J5=p['kOnADP']*ADP*pAMPK-p['kOffADP']*ADP_pAMPK
        J6=p['kOnATP']*ATP*pAMPK-p['kOffATP']*ATP_pAMPK
        J7=_divide(p['kCaMKK']*CaMKK_act*AMPK,p['KmCaMKK']+AMPK)
        J8=_divide(p['kCaMKK']*CaMKK_act*AMP_AMPK,p['KmCaMKK']+AMP_AMPK)
        J9=_divide(p['kCaMKK']*CaMKK_act*ADP_AMPK,p['KmCaMKK']+ADP_AMPK)
        J10=_divide(p['kCaMKK']*CaMKK_act*ATP_AMPK,p['KmCaMKK']+ATP_AMPK)
        J11=_divide(p['kLKB1']*p['LKB1tot']*AMPK,p['KmLKB1']+AMPK)
        J12=_divide(p['kLKB1']*p['LKB1tot']*AMP_AMPK,p['alphaLKB1']*p['KmLKB1']+AMP_AMPK)
        J13=_divide(p['kLKB1']*p['LKB1tot']*ADP_AMPK,p['alphaLKB1']*p['KmLKB1']+ADP_AMPK)
        J14=_divide(p['kPP']*p['PPtot']*pAMPK,p['KmPP']+pAMPK)
        J15=_divide(p['kPP']*p['PPtot']*AMP_pAMPK,p['alphaPP']*p['KmPP']+AMP_pAMPK)
        J16=_divide(p['kPP']*p['PPtot']*ADP_pAMPK,p['alphaPP']*p['KmPP']+ADP_pAMPK)
        J17=_divide(p['kPP']*p['PPtot']*ATP_pAMPK,p['KmPP']+ATP_pAMPK)
        # Literal native AMPKAR substrate weights: no ATP_pAMPK writer.
        J18=_divide(p['kAMPK']*pAMPK*AMPKAR,p['KmAMPK']+AMPKAR)
        J19=_divide(p['betaAMP']*p['kAMPK']*AMP_pAMPK*AMPKAR,p['KmAMPK']+AMPKAR)
        J20=_divide(p['kAMPK']*ADP_pAMPK*AMPKAR,p['KmAMPK']+AMPKAR)
        J21=_divide(p['kPP1']*p['PP1tot']*pAMPKAR,p['KmPP1']+pAMPKAR)
        JCa=p['kOnCaM']*Ca**3*CaM-p['kOffCaM']*CaCaM
        JCaMKK_act=_divide(p['kPhosCaM']*CaCaM**4*CaMKK,p['KmCaM']**4+CaCaM**4)
        JCaMKK_dephos=p['kDephosCaMKK']*CaMKK_act
    except (OverflowError,ZeroDivisionError) as error:
        raise ValueError('Unrepresentable source-coordinate rate arithmetic') from error
    # No Jgly/Jhydro/JAK/Joxphos/JCK, free-nucleotide or PCr balance is owned here.
    derivatives={
        'Ca':-JCa,'CaM':-JCa,'CaCaM':JCa,
        'CaMKK':-JCaMKK_act+JCaMKK_dephos,'CaMKK_act':JCaMKK_act-JCaMKK_dephos,
        'AMPK':-J1-J2-J3-J7-J11+J14,'pAMPK':-J4-J5-J6+J7+J11-J14,
        'AMP_AMPK':J1-J8-J12+J15,'ADP_AMPK':J2-J9-J13+J16,'ATP_AMPK':J3-J10+J17,
        'AMP_pAMPK':J4+J8+J12-J15,'ADP_pAMPK':J5+J9+J13-J16,'ATP_pAMPK':J6+J10-J17,
        'AMPKAR':-J18-J19-J20+J21,'pAMPKAR':J18+J19+J20-J21}
    if not all(math.isfinite(value) for value in derivatives.values()):
        raise ValueError('Nonfinite source-coordinate derivative')
    return derivatives


def reporter_fraction(state):
    """Native pAMPKAR fraction only, not RAMPKAR2 optics or AMPK catalytic flux."""
    s=_validated(state,STATE_NAMES)
    return _divide(s['pAMPKAR'],s['AMPKAR']+s['pAMPKAR'])
