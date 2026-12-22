"""Forecast parental MCF10A RNA and phospho-ERK after HGF without study outcomes."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
HOURS = [0,1,4,8,24,48]
DOSES = (40/79.7, 40/90.)
OUT = ROOT/'results/dusp6_hgf_forecast.json'


def paired_folds(treated, vehicle):
    """Skip the shared initial point and pair both quantities at every later time."""
    output = {}
    for readout, field in [('DUSP6_fold','m_DUSP6_nM'),('pERK_fold','D_nmol')]:
        a, b = treated[field], vehicle[field]
        if len(a) != len(b) or len(a) < 2 or a[0] != b[0] or any(
                not math.isfinite(v) or v <= 0 for v in (*a,*b)):
            raise ValueError('Nonpositive or unmatched HGF/control reporters')
        output[readout] = [x/y for x,y in zip(a[1:], b[1:])]
    return output


def main():
    import numpy as np
    sys.path.insert(0, str(ROOT/'src'))
    import predict_erk_gse282654 as erk
    import predict_dusp6_gse282654 as native
    from vhcell.dusp6_feedback import build_feedback_sbml
    from vhcell.dusp6_memory import Dusp6Memory
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse

    source = (ROOT/native.SOURCE).read_text()
    fit = (ROOT/'results/dusp6_memory_candidate.json').read_bytes()
    settings = Dusp6Memory(**json.loads(fit)['parameters'])
    revised = build_feedback_sbml(source, settings)
    audit = (ROOT/erk.AUDIT).read_bytes()
    if sha256(audit).hexdigest() != erk.AUDIT_SHA:
        raise ValueError('ERK reporter checksum')
    weights = json.loads(audit)['source_erk_species']
    xml = ET.fromstring(source)
    volumes = {e.get('id'):float(e.get('size')) for e in xml.iterfind('.//{*}compartment')}
    locations = {e.get('id'):e.get('compartment') for e in xml.iterfind('.//{*}species')}
    pars = {e.get('id'):float(e.get('value')) for e in xml.iterfind('.//{*}parameter')}
    hill_params = [pars['k2812_'+str(i)] for i in (3,4,5,6)]
    times = np.asarray(HOURS)*3600.
    report = dict(hours=HOURS[1:], fit_sha256=sha256(fit).hexdigest(), primary_HGF_nM=DOSES[0],
                  source_sha256=sha256(source.encode()).hexdigest(), variant_sha256=sha256(revised.encode()).hexdigest(),
                  pERK_observer='whole-cell amount of doubly phosphorylated ERK across audited complexes',
                  dose_basis='40 ng/mL divided by 79.7 kDa supplier predicted heterodimer; 90 kDa sensitivity',
                  relative_tolerances=[1e-9,1e-11], absolute_tolerance_nM=1e-14,
                  pilot='1e-7 versus 1e-9 at 1e-12 nM absolute tolerance failed the unchanged all-state convergence criterion (23.2845) for native 40/79.7 nM HGF.',
                  maximum_scaled_errors={}, forecasts=[], reporter_trajectories=[])
    for name, sbml in [('native',source),('feedback',revised)]:
        for dose in (0., *DOSES):
            initial_ligands = {n:dose if n=='HGF' else 0. for n in LIGANDS}
            rhs = ConcentrationRHS(sbml,initial_ligands)
            native.verify_ligands(initial_ligands,{n:float(rhs.initial_state[rhs.species.index(n)]) for n in LIGANDS},
                                  {n:volumes[locations[n]] for n in LIGANDS})
            for grade, rtol in [('standard',1e-9),('tight',1e-11)]:
                solved = integrate_sparse(rhs,times,relative_tolerance=rtol,absolute_tolerance=1e-14,jacobian_mode='fixed')
                if not solved['success'] or not solved['all_finite'] or not np.array_equal(solved['trajectory'][:,0],times):
                    raise ValueError('HGF integration failed')
                state = solved['trajectory'][:,1:]
                if grade == 'standard':
                    coarse = state.copy()
                else:
                    error = float(np.max(abs(state-coarse)/(1e-9+1e-5*np.maximum(abs(state),abs(coarse)))))
                    if error > 1:
                        raise ValueError(f'HGF tolerance comparison: {name} {dose} {error}')
                    report['maximum_scaled_errors'][f'{name}_{dose}'] = error
                    projected = erk.project(state, list(rhs.species), weights, volumes, hill_params)
                    report['reporter_trajectories'].append(dict(model=name,HGF_nM=dose,**projected))
                    if dose == 0:
                        vehicle = projected
                    else:
                        report['forecasts'].append(dict(model=name,HGF_nM=dose,**paired_folds(projected,vehicle)))
            print(name, dose, file=sys.stderr, flush=True)
    with OUT.open('x') as stream:
        json.dump(report, stream, allow_nan=False, separators=(',',':'))
        stream.write('\n')


if __name__ == '__main__':
    main()
