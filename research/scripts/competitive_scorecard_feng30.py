"""Integrate three disjoint, prospectively frozen KOLF-to-Feng intervention cohorts."""

import math


def add_rows(load, add):
    earlier_targets = set()
    for name, label, model, training, primary in (
        (
            'denoise30',
            'Donor covariance filtering',
            'selected',
            463,
            ('shrunk_slope', 'tuned_liu', 'scaled_donor', 'previous_blend'),
        ),
        (
            'expand30',
            'Expanded training and shared RNA programs',
            'selected',
            2642,
            ('original_slope', 'diagonal', 'scaled_donor', 'tuned_liu', 'expanded_blend'),
        ),
        (
            'median30',
            'Median-reference slope–Liu ensemble',
            'median_blend',
            2642,
            ('receiving_median', 'mean_blend', 'tuned_liu', 'median_liu'),
        ),
    ):
        prefix = f'competitive_feng_{name}_'
        names = [prefix + 'scores.json.gz', prefix + 'frozen.json.gz']
        scores, seal = [load(path) for path in names]
        if scores['bank_sha256'] != seal['bank_sha256']:
            raise ValueError('Feng frozen and scored bank checksums differ')
        if name == 'median30':
            targets, panel = seal['targets'], seal['genes']
        else:
            names.append(prefix + ('validation' if name == 'denoise30' else 'roster') + '.json.gz')
            registry = load(names[-1])
            targets, panel = registry['held'], registry['panel']
        measured = scores['targets']
        if (
            len(set(targets)) != len(targets)
            or len(set(measured)) != len(measured)
            or not set(measured) <= set(targets)
            or set(targets) & earlier_targets
            or set(targets) & set(panel)
        ):
            raise ValueError('Feng intervention or downstream axes overlap or differ')
        earlier_targets.update(targets)
        dropped = scores['dropped' if name == 'denoise30' else 'dropped_genes']
        if len(panel) != scores['readouts'] + len(dropped):
            raise ValueError('Feng scored and registered gene counts differ')
        if 'missing' in scores and set(scores['missing']) != set(targets) - set(measured):
            raise ValueError('Feng outcome coverage differs from registered targets')
        estimates = scores['scores' if name == 'denoise30' else 'metrics']
        bound = 'controlled_lower' if name == 'denoise30' else 'lower'
        gate = {
            comparator: all(
                scores['paired'][comparator][f'{metric}_{bound}'] > 0 for metric in ('mae', 'association')
            )
            for comparator in primary
        }
        passed = scores['superiority' if name == 'denoise30' else 'selected_superior']
        if all(gate.values()) != passed:
            raise ValueError('Feng superiority receipt disagrees with the adjusted lower bounds')
        population = dict(
            reserved=len(targets), observed=len(measured), downstream_genes=scores['readouts']
        )
        for metric, title, unit in (
            ('mae', 'MAE', 'Feng adjusted-expression residual'),
            ('association', 'Matched correlation advantage', 'Pearson correlation difference'),
        ):
            values = {method: point[metric] for method, point in estimates.items()}
            intervals = {}
            for method, pair in scores['paired'].items():
                if method == model:
                    continue
                diff = values[method] - values[model] if metric == 'mae' else values[model] - values[method]
                if not math.isclose(pair[metric + '_gain'], diff, abs_tol=1e-12):
                    raise ValueError('Feng paired gain disagrees with the point estimates')
                intervals[method] = dict(gain=diff, gain_95_interval=pair[metric + '_ci95'])
                if method in primary:
                    intervals[method]['simultaneous_lower'] = pair[f'{metric}_{bound}']
            row = add(
                f'feng_{name}_{metric}',
                f'{label}, Feng iPSC downstream RNA',
                unit,
                values,
                model,
                f"{len(measured)} of {len(targets)} newly reserved perturbations, {scores['readouts']} downstream genes",
                'Independent KOLF2.1J perturbation profiles. No new Feng receiving outcomes used for prediction.',
                f'{training} receiving development interventions and the earlier 150 validation identities.',
                'New target identities in the established Feng experiment. Complete readouts scored across available targets.',
                names,
                title,
            )
            best = (min if metric == 'mae' else max)(values, key=values.get)
            row['best_point_estimate'] = dict(method=best, score=values[best])
            row['forecast_sha256'] = {'bank': seal['bank_sha256']}
            row['forecast_population'] = population
            row['joint_superiority'] = dict(
                passed=passed, by_comparator=gate, familywise_alpha=0.05, comparisons=2 * len(primary)
            )
            if metric == 'mae':
                row['paired_target_bootstrap'] = dict(draws=20000, comparisons=intervals)
            else:
                row['paired_target_jackknife'] = dict(comparisons=intervals)
            if name == 'expand30':
                size = scores['training_size']
                row['training_size'] = dict(
                    passed=scores['training_size_superior'],
                    model='diagonal',
                    comparator='original_slope',
                    gain=size[metric + '_gain'],
                    gain_95_interval=size[metric + '_ci95'],
                    simultaneous_lower=size[metric + '_lower'],
                )
            if name == 'median30' and metric == 'association':
                row['reference_centered'] = {
                    method: point['centered'] for method, point in estimates.items()
                }
