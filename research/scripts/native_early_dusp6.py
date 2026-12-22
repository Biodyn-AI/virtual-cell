"""Retrospective native early DUSP6 time course, with no experimental inputs."""
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time
import xml.etree.ElementTree as ET


ROOT=Path(__file__).resolve().parents[1]
SELF='scripts/native_early_dusp6.py'
TEST='tests/test_native_early_dusp6.py'
OUT='results/native_early_dusp6.json'
HELP='scripts/predict_dusp6_gse282654.py'
AUDIT='scripts/dusp6_rna_induction_ceiling.py'
ANCHOR='results/gse282654_erk_prediction.json'
PINS={HELP:'0bd2d554756e78f03b96eb86ba94c9b8a3b5135379ad0736512c32853d5cec7d',
      AUDIT:'76595c1d12a80cacc1bf8f303e9d6d4781640e2f2e770b61299865cb48ab5e39',
      ANCHOR:'866350b3f364a2b292bde84bd25be32aeafc03cdc0ad02599a9f35e52ba1f133'}
MINUTES=(0,20,40,60,120,240,480)


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def outputs(np,trace,kinetics):
    rna,promoter,erk,rsk=trace.T
    need(np.isfinite(trace).all() and (trace>=0).all() and min(rna[0],promoter[0])>0,'Reporter domain')
    basal,gain,k1,n1,k2,n2=kinetics
    z=(erk/k1)**n1+(rsk/k2)**n2
    h=z/(1+z)
    birth=promoter*(basal+gain*h)
    return dict(H=h,production_nM_s=birth,RNA_fold=rna/rna[0],birth_fold=birth/birth[0])


def main():
    need(not (ROOT/OUT).exists() and sys.platform=='linux' and os.sched_getaffinity(0)=={0}
         and os.environ.get('TMPDIR')=='/dev/shm','Fresh RAM-based single-core launch')
    for name,h in PINS.items():
        need(digest(name)==h,'Pin '+name)
    native=runpy.run_path(str(ROOT/HELP))
    for name,h in native['PINS'].items():
        need(digest(name)==h,'Native pin '+name)
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS,integrate_sparse
    started=time.monotonic()
    native['resource_check'](started,pre=True)
    original=(ROOT/native['SOURCE']).read_bytes()
    k=runpy.run_path(str(ROOT/AUDIT))['audit'](original)
    kinetics=tuple(float(k['k2812_'+str(i)]) for i in range(1,7))
    xml=ET.fromstring(original)
    species={e.get('id'):e for e in xml.iterfind('.//{*}species')}
    volumes={e.get('id'):float(e.get('size')) for e in xml.iterfind('.//{*}compartment')}
    promoters=[Fraction(species[n].get('initialConcentration')) for n in ('ag_DUSP6','ig_DUSP6')]
    need(k['k2530']*promoters[1]==k['k2671']*promoters[0] and kinetics[:2]==(.007120649,.1),'Promoter equilibrium')
    anchor=json.loads((ROOT/ANCHOR).read_bytes())
    need(anchor['passed'] and anchor['time_hours']==[0,1,4,8,24,48],'Anchor grid')
    refs={(r['dose_nM'],r['precision']):r for r in anchor['cases']}
    seconds=np.asarray(MINUTES,dtype=float)*60
    report=dict(passed=False,minutes=MINUTES,model_only=True,retrospective=True,primary_precision='tight',
                assumption='Native initial stock and one EGF bolus. 3.12 nM assumes the 20 ng/mL material shares the molecular mass used for 10 ng/mL.',
                code_sha256=digest(SELF),pins=PINS,kinetics=kinetics,active_promoter_nM=float(promoters[0]),cases=[])
    precision_error=anchor_error=promoter_error=0.
    try:
        for dose in (0.,1.56,3.12):
            requested={n:(dose if n=='E' else 0.) for n in LIGANDS}
            rhs=ConcentrationRHS(original.decode(),requested)
            need(len(rhs.species)==len(set(rhs.species))==1196,'Native coordinates')
            native['verify_ligands'](requested,{n:float(rhs.initial_state[rhs.species.index(n)]) for n in LIGANDS},
                                      {n:volumes[species[n].get('compartment')] for n in LIGANDS})
            other=[i for i,n in enumerate(rhs.species) if n!='E']
            if dose==0.: initial=rhs.initial_state[other].copy()
            else: need(np.array_equal(initial,rhs.initial_state[other]),'Matched initialization')
            indices=[rhs.species.index(n) for n in ('m_DUSP6','ag_DUSP6','ppERKnuc','pRSKnuc')]
            for grade,rtol in native['TOLERANCES'].items():
                solved=integrate_sparse(rhs,seconds,relative_tolerance=rtol,absolute_tolerance=1e-12,jacobian_mode='fixed')
                trace=solved['trajectory']
                need(solved['success'] and solved['all_finite'] and trace.shape==(7,1197)
                     and np.array_equal(trace[:,0],seconds),'Native output')
                state=trace[:,1:]
                observed=state[:,indices]
                series=outputs(np,observed,kinetics)
                promoter_error=max(promoter_error,float(np.max(abs(observed[:,1]-float(promoters[0])))))
                for row,t,birth in zip(state,seconds,series['production_nM_s']):
                    rhs(t,row)
                    need(math.isclose(rhs.roadrunner['vTC92'],birth*volumes['Cytoplasm'],rel_tol=1e-10),'Executable birth-rate agreement')
                if dose in (0.,1.56):
                    for field,values in [('m_DUSP6_nM',observed[:,0]),('H',series['H'])]:
                        ref=refs[dose,grade][field][:4]
                        anchor_error=max(anchor_error,*[native['scaled_error'](values[i],v) for i,v in zip((0,3,5,6),ref)])
                if grade=='standard':
                    standard=state.copy()
                else:
                    precision_error=max(precision_error,float(np.max(abs(standard-state)/(1e-9+1e-5*np.maximum(abs(standard),abs(state))))))
                    report['cases'].append(dict(dose_nM=dose,initial_RNA_nM=observed[0,0],initial_birth_nM_s=series['production_nM_s'][0],
                        **{n:series[n].tolist() for n in ('RNA_fold','birth_fold','H')}))
                native['resource_check'](started)
        report.update(native_1196_precision_scaled_error=precision_error,H_RNA_anchor_scaled_error=anchor_error,
                      promoter_max_drift_nM=promoter_error)
        need(max(precision_error,anchor_error)<=1 and promoter_error<=1e-16,'Precision, anchor or constant promoter')
        report['passed']=True
    except Exception as exc:
        report['failure']=str(exc)[:300]
    report['resources']=native['resource_check'](started)
    body=(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    need(len(body)+sum((ROOT/p).stat().st_size for p in (SELF,TEST))<=10240,'10 KiB limit')
    with (ROOT/OUT).open('xb') as stream: stream.write(body)
    return report['passed']


if __name__=='__main__':
    raise SystemExit(0 if main() else 1)
