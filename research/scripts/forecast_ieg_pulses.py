"""Freeze FOS/MYC RNA and protein forecasts on three culture-specific EGF protocols."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vhcell.dusp6_feedback import build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.ieg_protein import OBSERVABLE_SHA, read_observables, protein_observers, protein_trace
from vhcell.ieg_variants import VARIANTS, apply_expression_revision
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.rna_reporters import rna_trace, select_rna
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS
from predict_dusp6_gse282654 import SOURCE
from predict_egf_glycolysis import scaled

RNA = [0, 20, 40, 60, 120, 240, 480]
PROTEIN = [0, 20, 40, 60, 120, 240, 360, 480, 720, 960, 1200, 1440, 1800, 2880]
COHORTS = {'golan_protein': (20, PROTEIN), 'amit_rna': (24, RNA), 'zeisel_rna': (48, RNA)}
OBSERVABLES = ROOT / 'data/sparced/input_files/Observables.txt'
FIT = ROOT / 'results/dusp6_memory_candidate.json'


def predict(name, *, rna_symbols='FOS,MYC', cohorts=COHORTS):
    source = (ROOT / SOURCE).read_text()
    settings = Dusp6Memory(**json.loads(FIT.read_bytes())['parameters'])
    variant, fits = apply_expression_revision(build_feedback_sbml(source, settings), name, ROOT / 'results')
    rhs = ConcentrationRHS(variant, {ligand: 0. for ligand in LIGANDS})
    model = ET.fromstring(source)
    volumes = {e.get('id'): float(e.get('size')) for e in model.iterfind('.//{*}compartment')}
    locations = {e.get('id'): e.get('compartment') for e in model.iterfind('.//{*}species')}
    proteins = protein_observers(read_observables(OBSERVABLES), 'FOS,MYC', rhs.species, locations, volumes)
    rnas = select_rna(rhs.species, rna_symbols)
    output = dict(variant=name, source_sha256=sha256(source.encode()).hexdigest(),
                  sbml_sha256=sha256(variant.encode()).hexdigest(), states=len(rhs.species),
                  dusp6_fit_sha256=sha256(FIT.read_bytes()).hexdigest(), expression_revisions=fits,
                  observables_sha256=OBSERVABLE_SHA, bolus_EGF_nM=3.12, cohorts={})
    previous = {}
    for rtol in (1e-9, 1e-11):
        # In a single ligand-free integration collect the three starting states.
        preparation = preincubate(rhs, 48*3600, sample_seconds=(20*3600, 24*3600), rtol=rtol, atol=1e-14)
        if not previous:
            previous['preparation'] = preparation.y.copy()
        else:
            output['preparation_scaled_error'] = scaled(np, previous['preparation'], preparation.y, 1e-9)
            if output['preparation_scaled_error'] > 1:
                raise ValueError(f'Preparation precision failed: {output["preparation_scaled_error"]}')
        for cohort, (hours, minutes) in cohorts.items():
            prepared = preparation.y[:,list(preparation.t).index(hours*3600)]
            initial = add_ligand_bolus(rhs.species, prepared, 'E', 3.12)
            times = np.asarray(minutes)*60.
            simulation = solve_ivp(rhs, (0., times[-1]), initial, t_eval=times, method='BDF',
                                   jac=BoundedSparseJacobian(rhs), rtol=rtol, atol=1e-14)
            if not simulation.success or not np.array_equal(simulation.t, times) or not np.isfinite(simulation.y).all():
                raise ValueError('Incomplete EGF response: ' + simulation.message)
            if cohort not in previous:
                previous[cohort] = simulation.y.copy()
            else:
                error = scaled(np, previous[cohort], simulation.y, 1e-9)
                if error > 1:
                    raise ValueError(f'All-state precision failed for {cohort}: {error}')
                readings = (protein_trace(simulation.y, proteins) if cohort == 'golan_protein' else
                            rna_trace(simulation.y, rnas, absolute_tolerance=1e-14))
                output['cohorts'][cohort] = dict(hours_without_added_ligand=hours, minutes=minutes,
                    all_state_scaled_error=error, readings=readings,
                    free_EGF_prebolus_nM=float(prepared[rhs.species.index('E')]))
        print(f'{name} rtol {rtol:g} complete', flush=True, file=sys.stderr)
    return output


def assemble(parts):
    if len(parts) != len(VARIANTS) or {p['variant'] for p in parts} != set(VARIANTS):
        raise ValueError('Four distinct frozen model arms required')
    golan = dict(rna_minutes=RNA, protein_minutes=PROTEIN, models={})
    amit = dict(rna_minutes=RNA, models={})
    for part in parts:
        name = part['variant']
        golan['models'][name] = {}
        amit['models'][name] = {}
        for gene in ('FOS', 'MYC'):
            for table, cohort, key in [(golan, 'golan_protein', 'protein_fold'), (golan, 'zeisel_rna', 'rna_fold'),
                                       (amit, 'amit_rna', 'rna_fold')]:
                series = part['cohorts'][cohort]
                folds = series['readings'][gene]['own_initial_fold']
                if (series['minutes'] != table[key.replace('_fold', '_minutes')] or folds is None
                        or len(folds) != len(series['minutes']) or not np.isfinite(folds).all()
                        or min(folds) <= 0 or folds[0] != 1):
                    raise ValueError(f'Invalid {name} {gene} {cohort} forecast')
                table['models'][name].setdefault(gene, {})[key] = folds
    return golan, amit


def write(path, document):
    with path.open('x') as stream:
        json.dump(document, stream, allow_nan=False, separators=(',', ':'))
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=[*VARIANTS, 'assemble'])
    parser.add_argument('--directory', required=True, type=Path)
    args = parser.parse_args()
    def destination(name):
        return args.directory / f'ieg_pulse_{name}.json'
    if args.arm != 'assemble':
        write(destination(args.arm), predict(args.arm))
    else:
        parts = [json.loads(destination(name).read_bytes()) for name in VARIANTS]
        golan, amit = assemble(parts)
        write(destination('golan_forecast'), golan)
        write(destination('amit_forecast'), amit)


if __name__ == '__main__':
    main()
