"""Native, pre-RPPA forecast. Only declared derived time courses leave RAM."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import runpy
import signal
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/predict_erk_gse282654.py'
TEST = 'tests/test_predict_erk_gse282654.py'
OUTPUT = 'results/gse282654_erk_prediction.json'
HELPER = 'scripts/predict_dusp6_gse282654.py'
HELPER_SHA = '0bd2d554756e78f03b96eb86ba94c9b8a3b5135379ad0736512c32853d5cec7d'
AUDIT = 'results/erk_energy_boundary_audit_v1.json'
AUDIT_SHA = 'cc5fb85ad9ddb46c06c35161d9778ca953d98a6889799654e7033fa6e26315c4'
ANCHOR = 'results/gse282654_dusp6_prediction.json'
ANCHOR_SHA = '5039252a85881bd45917f2e7aa81664eeabd718aaa0063ed48c44e45d9d05380'
HOURS = [0, 1, 4, 8, 24, 48]
FIELDS = ('D_nmol', 'S_nmol', 'ppERKnuc_nM', 'pRSKnuc_nM', 'H', 'm_DUSP6_nM')
PROTOCOL = dict(dose_nM=[0., 1.56], time_hours=HOURS, report_precision='tight',
    maximum_complete_source_test_result_bytes=20480,
    rtol=dict(standard=1e-7, tight=1e-9), atol_nM=1e-12, jacobian='fixed',
    native_initialization='XML; one initial EGF bolus, other six ligands zero; exact amount roundtrip',
    amount='D=sum(c_nM*V_L) over audit weight2 states ONCE; S analogous weight1; nmol, no total ERK division',
    measurement='whole lysate, equal recovery of every included state and equal per-cell loading',
    envelope='log2[D_E/(D_P+S_P)]..log2[(D_E+S_E)/D_P], conditional mono recognition 0..1 relative to double',
    caveat='Not a CI; antibody epitope/isoform/complex recovery and protein-loading equivalence unvalidated',
    convergence='each selected point: 1e-9 native nM or H +1e-5 maxabs; amount abs is 1e-9*sum(selected V)',
    retention='all six projected fields at all six times; full1196 solver returns RAM only',
    limits=dict(CPU_seconds=420, wall_seconds=480, RSS_bytes=2684354560),
    helper_sha256=HELPER_SHA, audit_sha256=AUDIT_SHA, RNA_anchor_sha256=ANCHOR_SHA)


def need(value, reason):
    if not value:
        raise ValueError(reason)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def frozen_digest():
    return sha(encoded(dict(protocol=PROTOCOL, source_sha256=sha((ROOT/SELF).read_bytes()))))


def project(trace, columns, weights, volumes, params):
    indices = {name: columns.index(name) for name in columns}
    selected = {w: sorted(k for k, row in weights.items() if row['activation_phosphate_ledger_weight'] == w) for w in (1, 2)}
    need(all(selected.values()), 'BOTH_ERK_CLASSES')
    result = {name: [] for name in FIELDS}
    for row in trace:
        for weight, field in ((2, 'D_nmol'), (1, 'S_nmol')):
            values = [float(row[indices[k]]) for k in selected[weight]]
            need(all(math.isfinite(x) and x >= 0 for x in values), 'ERK_DOMAIN')
            result[field].append(math.fsum(x*volumes[weights[k]['compartment']] for x, k in zip(values, selected[weight])))
        erk, rsk, rna = (float(row[indices[n]]) for n in ('ppERKnuc', 'pRSKnuc', 'm_DUSP6'))
        need(all(math.isfinite(x) and x >= 0 for x in (erk, rsk, rna)), 'NUCLEAR_RNA_DOMAIN')
        z = (erk/params[0])**params[1]+(rsk/params[2])**params[3]
        for field, value in zip(FIELDS[2:], (erk, rsk, z/(1+z), rna)):
            result[field].append(value)
    return result


def summarize(cases, amount_abs, anchors):
    rows = {(r['dose_nM'], r['precision']): r for r in cases}
    need(len(rows) == len(cases) == 4 and set(rows) == {(d, p) for d in (0., 1.56) for p in ('standard', 'tight')}, 'FOUR_CASES')
    need(set(anchors) == set(rows), 'FOUR_RNA_ANCHORS')
    maxima = {}
    for field in FIELDS:
        absolute = amount_abs.get(field, 1e-9)
        for r in rows.values():
            need(len(r[field]) == 6 and all(math.isfinite(v) and v >= 0 for v in r[field]), 'COMPLETE_FIELD')
        maxima[field] = max(abs(x-y)/(absolute+1e-5*max(abs(x), abs(y))) for dose in (0., 1.56)
                            for x, y in zip(rows[dose, 'standard'][field], rows[dose, 'tight'][field]))
    anchor = max(abs(rows[key]['m_DUSP6_nM'][4]-value)/(1e-9+1e-5*max(abs(rows[key]['m_DUSP6_nM'][4]), abs(value)))
                 for key, value in anchors.items())
    need(max(maxima.values()) <= 1 and anchor <= 1, 'PAIRED_OR_RNA_ANCHOR')
    E, P = rows[1.56, 'tight'], rows[0., 'tight']
    need(all(v > 0 for r in (E, P) for v in r['D_nmol']), 'DOUBLE_POSITIVE')
    logratio = [math.log2(x)-math.log2(y) for x, y in zip(E['D_nmol'], P['D_nmol'])]
    lower = [math.log2(x)-math.log2(y+s) for x, y, s in zip(E['D_nmol'], P['D_nmol'], P['S_nmol'])]
    upper = [math.log2(x+s)-math.log2(y) for x, s, y in zip(E['D_nmol'], E['S_nmol'], P['D_nmol'])]
    return dict(log2_D_EGF_over_PBS=logratio, mono_recognition_outer_log2=dict(lower=lower, upper=upper),
                standard_tight_max_scaled=maxima, RNA_24h_anchor_max_scaled_error=anchor)


def run(seal):
    need(seal == frozen_digest() and sys.platform == 'linux' and os.sched_getaffinity(0) == {0}, 'FROZEN_ONE_CPU')
    need(os.environ.get('TMPDIR') == '/dev/shm', 'RAM_TEMPORARIES')
    need(not (ROOT/OUTPUT).exists(), 'FRESH_OUTPUT')
    need(sha((ROOT/HELPER).read_bytes()) == HELPER_SHA, 'HELPER_SHA')
    helper = runpy.run_path(str(ROOT/HELPER), run_name='held_native_runtime')
    started = time.monotonic(); helper['resource_check'](started, pre=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (420, 421))
    signal.signal(signal.SIGALRM, lambda *args: helper['resource_check'](started))
    signal.setitimer(signal.ITIMER_REAL, 5, 5)
    result = dict(passed=False, frozen_protocol_sha256=seal, time_hours=HOURS,
                  cases=[], RPPA_values_read=0, parameter_fit=False)
    try:
        pins = {**helper['PINS'], HELPER: HELPER_SHA, AUDIT: AUDIT_SHA, ANCHOR: ANCHOR_SHA}
        for name, digest in pins.items(): need(sha((ROOT/name).read_bytes()) == digest, 'PIN:'+name)
        sys.path.insert(0, str(ROOT/'src'))
        import numpy as np
        from vhcell.signaling import LIGANDS
        from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse
        source = (ROOT/helper['SOURCE']).read_text(); xml = ET.fromstring(source)
        volumes = {e.get('id'): float(e.get('size')) for e in xml.iterfind('.//{*}compartment')}
        species = {e.get('id'): e.attrib for e in xml.iterfind('.//{*}species')}
        params = {e.get('id'): float(e.get('value')) for e in xml.iterfind('.//{*}parameter')}
        audit = json.loads((ROOT/AUDIT).read_bytes()); weights = audit['source_erk_species']
        need(audit['passed_source_metadata_checks'] is True, 'AUDIT_ACCEPTED')
        for name, row in weights.items():
            need(species[name]['compartment'] == row['compartment'] and species[name]['hasOnlySubstanceUnits'] == 'false', 'ERK_IDENTITY')
        amount_abs = {field: 1e-9*sum(volumes[row['compartment']] for row in weights.values()
                      if row['activation_phosphate_ledger_weight'] == w) for w, field in ((2, 'D_nmol'), (1, 'S_nmol'))}
        old = json.loads((ROOT/ANCHOR).read_bytes())
        anchors = {(r['dose_nM'], r['precision']): r['m_DUSP6_nM'][-1] for r in old['cases'] if r['dose_nM'] in (0., 1.56)}
        for dose in (0., 1.56):
            requested = {name: dose if name == 'E' else 0. for name in LIGANDS}
            rhs = ConcentrationRHS(source, requested)
            need(len(rhs.species) == len(set(rhs.species)) == 1196, 'NATIVE_1196')
            if dose == 0.:
                initial_stock = rhs.initial_state.copy()
            else:
                other = [i for i, name in enumerate(rhs.species) if name != 'E']
                need(np.array_equal(rhs.initial_state[other], initial_stock[other]), 'MATCHED_NONLIGAND_STOCK')
            helper['verify_ligands'](requested, {n:float(rhs.initial_state[rhs.species.index(n)]) for n in LIGANDS},
                                     {n:volumes[species[n]['compartment']] for n in LIGANDS})
            for precision, rtol in PROTOCOL['rtol'].items():
                sim = integrate_sparse(rhs, np.array(HOURS, dtype=float)*3600., relative_tolerance=rtol,
                                       absolute_tolerance=1e-12, jacobian_mode='fixed')
                need(sim['success'] and sim['all_finite'] and sim['trajectory'].shape == (6, 1197)
                     and np.array_equal(sim['trajectory'][:, 0], np.array(HOURS)*3600), 'COMPLETE_NATIVE_TIMES')
                projected = project(sim['trajectory'], sim['columns'], weights, volumes,
                                    [params['k2812_'+str(i)] for i in (3, 4, 5, 6)])
                result['cases'].append(dict(dose_nM=dose, precision=precision, **projected,
                    represented_initial_E_nM=float(rhs.initial_state[rhs.species.index('E')]),
                    **{k:sim[k] for k in ('nfev', 'njev', 'nlu')}))
                helper['resource_check'](started)
        result.update(summarize(result['cases'], amount_abs, anchors), passed=True,
            D_species=[n for n, r in weights.items() if r['activation_phosphate_ledger_weight'] == 2],
            S_species=[n for n, r in weights.items() if r['activation_phosphate_ledger_weight'] == 1],
            amount_unit='nmol=nM*L; no phosphate-weight multiplication or total-ERK division',
            measurement_hypothesis=PROTOCOL['measurement'], envelope_caveat=PROTOCOL['caveat'])
        for name, digest in pins.items(): need(sha((ROOT/name).read_bytes()) == digest, 'PIN_AFTER:'+name)
        need(seal == frozen_digest(), 'SOURCE_AFTER')
    except Exception as error:
        result.update(passed=False, failure=dict(type=type(error).__name__, message=str(error)[:200]))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    result['resources'] = helper['resource_check'](started)
    body = encoded(result)
    need(sum((ROOT/n).stat().st_size for n in (SELF, TEST))+len(body) <= 20480, 'COMPLETE_FORECAST_CAP')
    with (ROOT/OUTPUT).open('xb') as stream: need(stream.write(body) == len(body), 'COMPLETE_WRITE')
    return result


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--run': print(json.dumps(run(sys.argv[2]), sort_keys=True))
    else: print(json.dumps(dict(frozen_protocol_sha256=frozen_digest(), protocol=PROTOCOL), sort_keys=True))
