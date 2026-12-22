"""Freeze forecasts using development labels, model simulations and receptor RNA only."""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from competitive_erbb import common_scale, mixture_weights
from competitive_erbb_imoto import MINUTES, LINES

DEV = LINES[:3]
OBS_TIMES = (0, 5, 15, 30, 45, 60, 90, 120)
EXTERNAL = dict(MCF7=[0, 5, 10, 20, 40, 90], MDAMB231=[0, 5, 10, 20, 40, 90], SKBR3=[0, 5, 20, 90])
CANDIDATES = ('donor_mean', 'receptor_neighbours', 'native_receptors', 'native_residual')
MARKERS = ('ERK', 'AKT_T308')
COLUMNS = ('MCF7', 'BT-474', 'MDA-MB-231', 'SK-BR-3')


def experimental(line):
    module = importlib.import_module(line)
    exp = module.ExperimentalData()
    exp.set_data()
    names = dict(ERK='Phosphorylated_ERK', AKT_T308='Phosphorylated_Akt')
    return {marker: np.array([exp.experiments[module.observables.index(name)][lig] for lig in ('EGF', 'HRG')])
            for marker, name in names.items()}


def on_clocks(curves, minutes, requested):
    return common_scale([np.interp(requested, minutes, row) for row in curves])


def forecast(target, marker, clocks, dose, observations, native, receptor_rna):
    donors = [line for line in DEV if line != target]
    profiles = np.array([on_clocks(observations[line][marker], OBS_TIMES, clocks) for line in donors])
    mean = profiles.mean(axis=0)
    distance = np.array([np.linalg.norm(receptor_rna[d] - receptor_rna[target]) for d in donors])
    neighbours = np.average(profiles, axis=0, weights=1 / (1 + distance) ** 2)

    def native_curve(line, selected_marker=marker):
        pair = native[line]['doses'][str(dose)]
        return on_clocks([pair[lig][selected_marker] for lig in ('E', 'H')], MINUTES, clocks)

    # The dose-matched donor simulations correct cross-line differences in shape.
    native_target = native_curve(target)
    corrected = mean + native_target - np.mean([native_curve(d) for d in donors], axis=0)
    methods = dict(zero=np.zeros_like(mean), donor_mean=common_scale(mean), receptor_neighbours=common_scale(neighbours),
                   native_reference=native_curve('reference'), native_receptors=native_target,
                   native_residual=common_scale(corrected))
    step = np.ones_like(mean)
    step[:, 0] = 0.
    methods['post_ligand_step'] = step
    methods['decay_60min'] = common_scale(step * np.exp(-np.asarray(clocks) / 60.))
    if marker == 'AKT_T308':
        methods['native_receptors_with_free_mono'] = native_curve(target, 'AKT_T308_including_ambiguous')
    if target in DEV:
        methods['same_line_other_lab'] = on_clocks(observations[target][marker], OBS_TIMES, clocks)
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    scratch, output = args.scratch.resolve(), args.output.resolve()
    release = scratch / 'imoto'
    os.chdir(release / 'python')
    sys.path.insert(0, str(Path.cwd()))
    observations = {line: experimental(line) for line in DEV}
    with (release / 'gene_expression/tpm_values.csv').open() as handle:
        genes = {r['']: r for r in csv.DictReader(handle)}
    receptors = {line: np.log1p([float(genes[g][column]) for g in ('EGFR', 'ERBB2', 'ERBB3', 'ERBB4')])
                 for line, column in zip(LINES, COLUMNS)}
    native = {line: json.loads((scratch / f'native_{line}.json').read_text()) for line in (*LINES, 'reference')}
    kemmer = json.loads((scratch / 'kemmer_model.json').read_text())['lines']
    weights = {}
    for marker in MARKERS:
        folds = [forecast(line, marker, OBS_TIMES, 10, observations, native, receptors) for line in DEV]
        truth = [common_scale(observations[d][marker])[:, 1:] for d in DEV]
        stack = [[fold[name][:, 1:] for fold in folds] for name in CANDIDATES]
        weights[marker] = mixture_weights(stack, truth).tolist()
    profiles = {}
    for study, lines, dose in [('Imoto', {line: OBS_TIMES for line in LINES}, 10), ('Kemmer', EXTERNAL, 5)]:
        profiles[study] = {}
        for line, clocks in lines.items():
            members = [json.loads((scratch / f'members/{line}-{member}.json').read_text()) for member in range(1, 31)]
            if any(m['line'] != line or m['member'] != n for n, m in enumerate(members, start=1)):
                raise ValueError('Ensemble member mismatch')
            imoto = np.mean([m['doses'][str(dose)] for m in members], axis=0)
            endpoints = {}
            for i, marker in enumerate(MARKERS):
                methods = forecast(line, marker, clocks, dose, observations, native, receptors)
                # Re-scaling after the blend would change its development objective.
                methods['development_blend'] = np.tensordot(weights[marker], [methods[n] for n in CANDIDATES], axes=1)
                if study == 'Imoto':
                    methods.pop('same_line_other_lab', None)
                methods['Imoto_30'] = on_clocks(imoto[:, i, :], MINUTES, clocks)
                if line in kemmer:
                    name = 'ERK' if marker == 'ERK' else 'AKT'
                    methods['Kemmer_PEtab'] = on_clocks([kemmer[line][lig][name] for lig in ('EGF', 'HRG')], MINUTES, clocks)
                endpoints[marker] = {name: array.tolist() for name, array in methods.items()}
            profiles[study][line] = dict(minutes=list(clocks), forecasts=endpoints)
    output.write_text(json.dumps(dict(source='598d74841b0f7a433c8d935c07c171c8f43b6cc2', weights=weights,
                                     candidates=CANDIDATES, profiles=profiles, development_cells=DEV,
                                     native_sbml=native['reference']['sbml_sha256']), sort_keys=True, allow_nan=False))
    print('Frozen', hashlib.sha256(output.read_bytes()).hexdigest(), weights)


if __name__ == '__main__':
    main()
