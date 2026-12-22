"""Does imposing the measured DUSP6 stock once sustain it or change RNA induction?"""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
ASSAY = 'results/dusp6_protein_baseline_comparison.json'
FORECAST = 'results/gse282654_dusp6_prediction.json'
NATIVE = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
FILES = {ASSAY:'9105ac996f28031b4ae96c48480528d2d4e6ae86185e51ba7fcd39a745e161ae',
         FORECAST:'5039252a85881bd45917f2e7aa81664eeabd718aaa0063ed48c44e45d9d05380',
         NATIVE:'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
         'src/vhcell/signaling_sparse.py':'260ad71a71a8a694dbffaa8b360ccac2cdc8de40fb1c0f1c8f3bac9b777c4162'}
HOURS = [0,0.5,2,6,12,24]
FORMS = ['MKP3','pERK_MKP3','ppERK_MKP3']


def free_concentration(copies, volume, avogadro, bound):
    if any(not math.isfinite(x) or x <= 0 for x in (copies,volume,avogadro)):
        raise ValueError('positive measured copies and reference units required')
    if len(bound) != 2 or any(not math.isfinite(x) or x < 0 for x in bound):
        raise ValueError('invalid initial bound concentrations')
    free = copies / (volume * avogadro * 1e-9) - sum(bound)
    if free < 0:
        raise ValueError('bound protein exceeds proposed total')
    return free


def main():
    if os.sched_getaffinity(0) != {0} or os.getenv('TMPDIR') != '/dev/shm':
        raise RuntimeError('requires remote CPU 0 and RAM temporary directory')
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_CPU,(180,181))
    contents = {name:(ROOT/name).read_bytes() for name in FILES}
    if any(hashlib.sha256(contents[n]).hexdigest()!=h for n,h in FILES.items()):
        raise ValueError('source, assay or forecast input changed')
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse

    assay = json.loads(contents[ASSAY])['comparison']
    forecast = json.loads(contents[FORECAST])
    n, v, na = (float(assay[k]) for k in
                ('observed_copies_per_cell','model_reference_volume_L','model_Avogadro_per_mol'))
    multiplier = v*na*1e-9
    source = contents[NATIVE].decode()
    times = np.array(HOURS)*3600.
    observations = []
    maximum_scaled_difference = 0.
    for dose in (0.,1.56):
        ligands = {name:(dose if name=='E' else 0.) for name in LIGANDS}
        for stock in ('native','observed_initial_stock'):
            rhs = ConcentrationRHS(source,ligands)
            indices = [rhs.species.index(f) for f in FORMS]
            rna = rhs.species.index('m_DUSP6')
            original = rhs.initial_state.copy()
            # The derivative callback receives the complete state at every call.
            # Only free DUSP6 changes, so existing protein complexes and ERK
            # moieties start at exactly their original amounts.
            if stock=='observed_initial_stock':
                rhs.initial_state[indices[0]] = free_concentration(n,v,na,original[indices[1:]])
                assert np.flatnonzero(rhs.initial_state!=original).tolist()==[indices[0]]
                assert math.isclose(sum(rhs.initial_state[indices])*multiplier,n,rel_tol=2e-15)
            previous = None
            for grade,rtol in [('standard',1e-7),('tight',1e-9)]:
                sim = integrate_sparse(rhs,times,relative_tolerance=rtol,absolute_tolerance=1e-12,jacobian_mode='fixed')
                arr = sim['trajectory']
                assert sim['success'] and sim['all_finite'] and np.array_equal(arr[:,0],times)
                selected = arr[:,[rna+1,*[i+1 for i in indices]]]
                assert (selected>=0).all()
                if previous is not None:
                    scaled = np.abs(selected-previous)/(1e-9+1e-5*np.maximum(selected,previous))
                    maximum_scaled_difference = max(maximum_scaled_difference,float(np.max(scaled)))
                    assert maximum_scaled_difference <= 1.
                if stock=='native':
                    anchor, = [c for c in forecast['cases'] if c['dose_nM']==dose and c['precision']==grade]
                    assert math.isclose(selected[-1,0],anchor['m_DUSP6_nM'][-1],rel_tol=1e-5,abs_tol=1e-9)
                observations.append({'stock':stock,'dose_nM':dose,'accuracy':grade,
                    'RNA_nM':selected[:,0].tolist(),'DUSP6_copy_equivalents':(selected[:,1:].sum(axis=1)*multiplier).tolist()})
                previous = selected.copy()
    return {'input_sha256':FILES,'hours':HOURS,'cases':observations,'maximum_scaled_state_difference':maximum_scaled_difference,
            'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'wall_seconds':time.monotonic()-started,
            'interpretation':'Sensitivity to a one-time addition of free DUSP6. Bound forms, all rates and other starting species retain their native values.'}


if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,allow_nan=False))
