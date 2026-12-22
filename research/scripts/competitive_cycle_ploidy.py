"""Fit genome-doubling hypotheses in Gemble's paired mass cohort and freeze group forecasts."""
import argparse
from pathlib import Path

import numpy as np

from competitive_cycle_mass import TRAIN_SHA
from hms48_source import digest
from lineage_clock import load, save


MASS_INPUT = 'd7a0db637796cb2a92bbc283d20c395c02f4f5528e63fee91d05af56750af2ea'
TIME_INPUT = '2fa76f7917aca6345e847d8cde4cef337fe5e7e004196cc3c261fcdd7402e93c'
DESIGNS = ('mass', 'mass_per_genome', 'mass_and_genome', 'mass_genome_interaction')


def ratio_of_means(diploid, tetraploid):
    return float(np.mean(tetraploid) / np.mean(diploid))


def log_design(mass, genome, design):
    size, copies = np.log(mass), np.log(genome)
    terms = [np.ones_like(size), size - copies if design == 'mass_per_genome' else size]
    if design in ('mass_and_genome', 'mass_genome_interaction'):
        terms.append(copies)
    if design == 'mass_genome_interaction':
        terms.append(size * copies)
    return np.column_stack(terms)


def fit_curves(development, clocks, reference_mass, size_ratio):
    mass, copies, duration = development.T
    diploid = mass[copies == 1]
    receiving_masses = np.r_[diploid, size_ratio * diploid]
    receiving_copies = np.repeat([1., 2.], len(diploid))
    midpoint = len(diploid)
    estimates = {'no_ploidy_effect': 1., 'source_ploidy_only': ratio_of_means(duration[copies == 1],duration[copies == 2])}
    for design in DESIGNS:
        donor_x = log_design(mass, copies, design)
        coefficients = np.linalg.lstsq(donor_x, np.log(duration), rcond=None)[0]
        # Common pooled log-normal smearing factor cancels in the ratio of arithmetic means.
        predicted = np.exp(log_design(receiving_masses, receiving_copies, design) @ coefficients)
        estimates[design] = ratio_of_means(predicted[:midpoint], predicted[midpoint:])
    for model, clock in clocks.items():
        for normalize in (False, True):
            method = model + ('_per_genome' if normalize else '_raw_mass')
            def log_clock(input_mass, genomes):
                relative_size = input_mass / reference_mass / (genomes if normalize else 1.)
                return np.log(np.interp(relative_size, clock['size_grid'], clock['g1_hours']))
            donor = log_clock(mass, copies)
            receiving = log_clock(receiving_masses, receiving_copies)
            # The intercept vanishes in the within-site effect. Use only the donor to learn the slope.
            slope = max(0., float(np.polyfit(donor, np.log(duration), 1)[0]))
            for extension, gain in [('',1.), ('_donor_gain',slope)]:
                predicted = np.exp(gain * receiving)
                estimates[method + extension] = ratio_of_means(predicted[:midpoint], predicted[midpoint:])
    return estimates


def freeze(reference):
    names = {'competitive_cycle_frozen': TRAIN_SHA, 'competitive_cycle_mass_frozen': MASS_INPUT,
             'competitive_cycle_mass_scores': TIME_INPUT}
    sources = {name: reference / (name + '.json.gz') for name in names}
    if any(digest(path) != names[name] for name, path in sources.items()):
        raise ValueError('The registered development files have changed')
    masses = load(sources['competitive_cycle_mass_frozen'])
    times = load(sources['competitive_cycle_mass_scores'])
    clocks = load(sources['competitive_cycle_frozen'])['lines']['RPE']['clocks']
    rows = []
    for group, genome in [('D', 1.), ('T', 2.)]:
        mass = masses['groups'][group]['mass']
        duration = times['groups'][group]['observed_hours']
        rows.extend(zip(mass, [genome] * len(mass), duration))
    development = np.asarray(rows)
    same_lab = ratio_of_means(development[development[:, 1] == 1, 0], development[development[:, 1] == 2, 0])
    panels = {}
    # Inputs are from flow cytometry, independent of the subsequent FUCCI timing assay.
    for panel, ratio, synthesis in [('independent_rpe', 1.98, 1.64), ('independent_hepatocyte', 2., 1.52),
                                     ('same_lab', same_lab, None)]:
        primary = fit_curves(development, clocks, masses['donor_median_pg'], ratio)
        if synthesis:
            primary['synthesis_balance'] = 2. / synthesis
        panels[panel] = {'volume_ratio': ratio, 'synthesis_ratio': synthesis, 'ratios': primary,
                         'mass_doubles_sensitivity': fit_curves(development, clocks, masses['donor_median_pg'], 2.)}
    return {'training_sha256': names, 'development_cells': len(rows), 'panels': panels}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    save(args.output, freeze(args.reference))
