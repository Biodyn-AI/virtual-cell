"""Scorecard rows for finite-sample RNA measurement forecasts computed from untreated controls."""

import numpy as np

PREFIX = 'competitive_wtc_transfer30_'
MODEL = 'resampled'
UNITS = 'mean single-cell natural log1p expression change'
INPUTS = (
    'Positive-depth untreated control-cell RNA, sequencing-library labels and the realized number of '
    'assigned treatment cells in each group. The fixed variants use a planned 200 cells for every '
    'group. Targeted-cell RNA values are accessible only to evaluation.'
)
FIT = (
    'Median over 511 whole-control-cell resampled means at the group size, minus the measured '
    'control mean. The analytical detection and binomial alternatives use the same controls.'
)


def paired(methods, targets):
    draws = np.random.default_rng(77432).integers(len(targets), size=(20000, len(targets)))

    def errors(method):
        return np.array([methods[method]['per_target_mae'][t] for t in targets])

    primary = errors(MODEL)
    comparison = {}
    for m in methods:
        if m != MODEL:
            diff = errors(m) - primary
            comparison[m] = dict(
                gain=float(diff.mean()),
                wins=int((diff > 0).sum()),
                ties=int((diff == 0).sum()),
                gain_95_interval=np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist(),
            )
    return dict(draws=len(draws), comparisons=comparison)


def add_rows(load, add):
    original_score = PREFIX + 'sampling_scores.json.gz'
    original_seal = PREFIX + 'sampling_frozen.json.gz'
    original = load(original_score)
    seal = load(original_seal)
    for key, label, norm in [
        ('h1_depth', 'WTC11 iPSC pilot', 53912),
        ('wtc_depth', 'WTC11 iPSC pilot', 1238),
        ('turin', 'Turin day-zero WTC11 hiPSC', 53912),
        ('turin_primed', 'Turin primed WTC11', 53912),
        ('cm', 'WTC11 cardiomyocyte', 53912),
        ('npc', 'WTC11 neural progenitor', 53912),
    ]:
        if key in ('cm', 'npc'):
            files = [
                PREFIX + key + '_sampling_scores.json.gz',
                PREFIX + key + '_sampling_frozen.json.gz',
            ]
            summary, receipt = [load(f) for f in files]
            if summary['forecast_sha256'] != receipt['sha256']:
                raise ValueError('The prospective measurement forecast differs from its sealed version')
            control_counts = summary['controls']
            forecast = {'bank': receipt['sha256']}
            evaluation = (
                'New differentiated state, forecast sealed before targeted-cell RNA was opened. '
                'Eligible library-level predictions are weighted by assigned treatment-cell count. '
                'The two differentiated states were measured by the same research group.'
            )
        else:
            files = [original_score, original_seal]
            summary = original['scores'][key]
            control_counts = {s: v['control_n'] for s, v in summary['conditions'].items()}
            forecast = {
                k: v
                for k, v in seal['matched'].items()
                if k == key + '.npz' or k.startswith(key + '_') and key.endswith('depth')
            }
            evaluation = (
                'Retrospective finite-sample readout experiment on previously evaluated biological outcomes. '
                + (
                    'The 58 perturbations were assessed within each sequencing library before averaging errors.'
                    if key.endswith('depth')
                    else 'The five perturbations were measured by a separate laboratory using shRNA.'
                )
            )
        population = dict(
            interventions=len(summary['targets']),
            genes=summary['genes'],
            control_cells=sum(control_counts.values()),
            libraries=len(control_counts),
        )
        methods = summary['methods']
        scores = {m: v['mae'] for m, v in methods.items()}
        row = add(
            'wtc_sampling30_' + key,
            label + ' finite-group downstream RNA',
            UNITS,
            scores,
            MODEL,
            population,
            INPUTS,
            FIT,
            evaluation + f' Library size normalization {norm:,}.',
            files,
        )
        row['paired_target_bootstrap'] = paired(methods, summary['targets'])
        row['forecast_sha256'] = forecast
        row['comparison_scope'] = (
            'Measurement-level alternatives with identical receiving-control access.'
        )
        if key not in ('cm', 'npc'):
            row['registered_pilot_turin_gate'] = original['passed']

    for cohort in ('pooled', 'reserved'):
        for key, label in [
            ('pilot', 'induced pluripotent stem cell'),
            ('cm', 'cardiomyocyte'),
            ('npc', 'neural progenitor'),
        ]:
            prospective = cohort == 'reserved'
            fname = (
                PREFIX + 'reserved_' + key + '_scores.json.gz'
                if prospective
                else PREFIX + key + '_pooled_scores.json.gz'
            )
            record = load(fname)
            sources = [fname]
            scores = {m: info['mae'] for m, info in record['methods'].items()}
            candidate = 'pooled_resampled'
            if prospective:
                prefile = PREFIX + 'reserved_preoutcome.json'
                seal = load(prefile)
                if record['forecast_sha256'] != seal['banks']['reserved'][key + '/forecasts.npz']:
                    raise ValueError(
                        'Held-identity forecast differs from the physical pre-outcome verification'
                    )
                alias_file = PREFIX + 'reserved_alias_scores.json.gz'
                masked = load(alias_file)
                sources.extend([prefile, alias_file])
                evaluation = (
                    'New, distinct intervention identities from the same libraries and untreated controls as the prior '
                    'analyses. All forecast banks were verified on USB before extracting the reserved expression. '
                    'The primary depth is 53,912 and the native-depth sensitivity reuses the same cells.'
                )
            else:
                evaluation = (
                    'Retrospective correction on the original panel after its library-first error had been studied. '
                    'Same intervention identities as the reference state experiment. These errors score the pooled '
                    'target contrast at 53,912 normalized reads per cell.'
                )
            row = add(
                'wtc_sampling30_' + cohort + '_' + key,
                'WTC11 ' + label + ' pooled finite-group RNA',
                UNITS,
                scores,
                candidate,
                dict(interventions=len(record['targets']), genes=record['genes']),
                INPUTS,
                'Pool independently resampled whole-cell means across contributing libraries before taking the '
                'median. Library weights follow assigned treatment-cell counts.',
                evaluation,
                sources,
            )
            if prospective:
                sensitivity = {}
                for phase, name in [('reserved', 'primary'), ('reserved-native', 'native')]:
                    estimate = masked['panels'][phase][key]
                    if (
                        estimate['targets'] != record['targets']
                        or estimate['genes'] != record['genes'] - 1
                    ):
                        raise ValueError(
                            'Alias sensitivity differs from the registered target/feature axes'
                        )
                    best = estimate['strongest']
                    sensitivity[name] = dict(
                        model_mae=estimate['methods'][candidate]['mae'],
                        strongest=best,
                        strongest_mae=estimate['methods'][best]['mae'],
                        gain_vs_strongest=estimate['methods'][best]['gain'],
                        ci95_vs_strongest=estimate['methods'][best]['ci95'],
                        positive_lower_vs_all=estimate['positive_lower_vs_all'],
                    )
                row['alias_sensitivity'] = dict(
                    guide=masked['guide'],
                    excluded=masked['current_symbol'],
                    ensembl=masked['ensembl'],
                    gene_count=record['genes'] - 1,
                    **sensitivity,
                )
            row['forecast_sha256'] = {'bank': record['forecast_sha256']}
            row['paired_target_bootstrap'] = dict(
                draws=20000,
                comparisons={
                    m: dict(
                        gain=v['benefit_of_pooled'],
                        gain_95_interval=v['ci95'],
                        wins=v['wins'],
                        ties=v['ties'],
                    )
                    for m, v in record['methods'].items()
                    if m != candidate
                },
            )
            row['comparison_scope'] = (
                'Matched receiving-control measurement comparisons, including the pooled zero-detection rule.'
            )
