"""Exact closed-pool F16BP obstruction; no solver, fit or new raw data."""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS={'G6P':1,'F6P':1,'F16BP':2,'GAP':1,'DHAP':1,'BPG':2,'ThreePG':1,
         'TwoPG':1,'PEP':1,'ATP':3,'ADP':2,'AMP':1,'Phosphate':1}
PINS={'results/egf_glycolysis_regulation.json':'6acf0667cd8e59d86c45450e165993b1719ca322705ca43d8cad52edf538805b',
      'results/egf_glycolysis_metabolomics_score.json':'49eb172d42ebca7ff5a93953a2974bcb9922f8be0faa5405d88ac5fb5a84927a',
      'src/vhcell/glycolysis_minute_reference_v1.py':'a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653'}


def need(value):
    if not value:raise ValueError('Closed-pool certificate assumptions violated')


def verify_stoichiometry(core,parameters):
    net={r:sum(WEIGHTS.get(n,0)*core.STOICHIOMETRY[i][j] for i,n in enumerate(core.STATE_NAMES))
         for j,r in enumerate(core.RATE_NAMES)}
    exceptions={r:v for r,v in net.items() if v}
    need(exceptions=={'NDPK':-1,'CK':-1} and parameters['NDPK_Vmax']==parameters['CK_Vmax']==0)
    adenylate=[sum(core.STOICHIOMETRY[core.STATE_NAMES.index(n)][j] for n in ['ATP','ADP','AMP'])
               for j in range(len(core.RATE_NAMES))]
    need(all(v==0 for v in adenylate))
    # The admitted 381-aa charging/elongation vector only lowers this pool:
    # -381 ATP +381 AMP +760 Pi; NTP/NDP/PPi carry zero weight here.
    forcing=-381*WEIGHTS['ATP']+381*WEIGHTS['AMP']+760*WEIGHTS['Phosphate']
    need(forcing==-2)
    return dict(zero_capacity_exceptions=exceptions,adenylate_row_zero=True,
                DUSP6_exchangeable_P_per_chain=forcing,weights=WEIGHTS)


def bound(initial,control_F16BP,observed_fold):
    need(all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in initial.values())
         and math.isfinite(control_F16BP) and control_F16BP>0 and math.isfinite(observed_fold) and observed_fold>0)
    f=lambda x:Fraction.from_float(float(x))
    p=sum(WEIGHTS.get(n,0)*f(x) for n,x in initial.items())
    a=sum(f(initial.get(n,0.)) for n in ['ATP','ADP','AMP'])
    maximum=(p-a)/2;need(maximum>=0)
    ratio=maximum/f(control_F16BP)
    rounded_up=float(ratio)
    if f(rounded_up)<ratio:rounded_up=math.nextafter(rounded_up,math.inf)
    required=2*f(observed_fold)*f(control_F16BP)+a
    return dict(exchangeable_P_M=float(p),adenylate_total_M=float(a),maximum_F16BP_M=float(maximum),
        maximum_F16BP_exact_rational=[str(maximum.numerator),str(maximum.denominator)],
        maximum_concentration_fold=rounded_up,observed_fold=observed_fold,
        minimum_exchangeable_P_for_observed_M=float(required),
        minimum_additional_exchangeable_P_M=float(max(Fraction(0),required-p)),
        maximum_compatible_control_F16BP_M=float(maximum/f(observed_fold)),
        minimum_volume_per_protein_factor=float(f(observed_fold)/ratio) if ratio>0 else None)


def main():
    for path,expected in PINS.items():need(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected)
    sys.path.insert(0,str(ROOT/'src'))
    from vhcell import glycolysis_minute_reference_v1 as core
    proof=verify_stoichiometry(core,core.nominal_parameters())
    r=json.loads((ROOT/'results/egf_glycolysis_regulation.json').read_bytes())
    score=json.loads((ROOT/'results/egf_glycolysis_metabolomics_score.json').read_bytes())
    need(r['passed']);rows=[]
    for grade in ['standard','tight']:
        c=r['controls'][grade]['states'];initial=dict(zip(r['state_names'],c[0]));j=r['state_names'].index('F16BP')
        for t,index in [(24,3),(48,4)]:
            obs=score['comparisons']['F16BP'][str(t)]
            for label,fold in [('geometric_mean',obs['observed_fold']),*[(f'run{i+1}',v) for i,v in enumerate(obs['observed_run_folds'])]]:
                rows.append(dict(precision=grade,hours=t,observation=label,control_F16BP_M=c[index][j],**bound(initial,c[index][j],fold)))
    result=dict(schema='egf_glycolysis_phosphate_bound_v1',passed=all(x['observed_fold']>x['maximum_concentration_fold'] for x in rows),
        input_sha256=PINS,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),proof=proof,checks=rows,
        scope='Ideal ODE with retained binary64 initial values interpreted as exact reals; all concentrations nonnegative; no NDPK/CK activity or new phosphoryl supply',
        normalization='Interpreting abundance per protein as concentration fold is conditional; volume/protein and bound/free material not calibrated',
        new_solver_calls=0,new_fit_parameters=0)
    body=(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    with (ROOT/'results/egf_glycolysis_phosphate_bound.json').open('xb') as stream:need(stream.write(body)==len(body))


if __name__=='__main__':main()
