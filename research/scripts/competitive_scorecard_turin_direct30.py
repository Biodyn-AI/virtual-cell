"""Report target-level uncertainty for the separate-laboratory Turin shRNA check."""

import math


def add_rows(load, add):
    files = ['competitive_turin_direct30_frozen.json.gz', 'competitive_turin_direct30_scores.json.gz']
    frozen, final = [load(name) for name in files]
    # The physical forecast receipt was hash-verified before receiving target-gene histograms were extracted.
    expected = 'c9cfa88d1c6238f0b64dc9b2ba93acd16efbdc6ce081b147ce090a33a778d2bb'
    if final['forecast_sha256'] != expected:
        raise ValueError('Turin target-detection score uses a different forecast bank')
    for state, state_id in (('hiPSC', 'day0'), ('hiPSC primed', 'primed')):
        observations = final['states'][state]['observed']
        cases = frozen['states'][state]
        if set(observations) != set(cases):
            raise ValueError('Turin scored target identities differ from the frozen roster')
        for group, group_id in (('source_overlap', 'overlap'), ('all_targets', 'all')):
            records = final['states'][state]['groups'][group]
            targets = records['targets']
            eligible = (
                set(cases)
                if group == 'all_targets'
                else {t for t, c in cases.items() if c['source_specific']}
            )
            if len(targets) != len(eligible) or set(targets) != eligible:
                raise ValueError('Turin scored population differs from source coverage')
            model = records['candidate']
            values = records['mae']
            expected_methods = set.intersection(*(set(cases[t]['forecasts']) for t in targets))
            if group == 'source_overlap':
                expected_methods -= {'thinning_with_shared_fallback', 'ratio_with_shared_fallback'}
            if set(values) != expected_methods:
                raise ValueError('Turin predictor coverage differs from the original bank')
            batches = {}
            for name in targets:
                obs = observations[name]
                if obs['positive'] + obs['zero'] != obs['total'] or not math.isclose(
                    obs['positive'] / obs['total'], obs['frequency']
                ):
                    raise ValueError('Turin target-gene detection frequency disagrees with the cell counts')
                for batch, coverage in cases[name]['coverage'].items():
                    if batch in batches and batches[batch] != coverage['control']:
                        raise ValueError('Turin targets use different matched SCR counts in the same batch')
                    batches[batch] = coverage['control']
            for method, score in values.items():
                errors = [
                    abs(cases[t]['forecasts'][method] - observations[t]['frequency']) for t in targets
                ]
                if not math.isclose(sum(errors) / len(targets), score, abs_tol=1e-12):
                    raise ValueError('Turin method error disagrees with the per-target frozen predictions')
            counts = dict(
                targets=len(targets),
                treated_cells=sum(observations[t]['total'] for t in targets),
                unique_controls=sum(batches.values()),
                matched_batches=sorted(batches),
            )
            row = add(
                f'turin_direct30_{state_id}_{group_id}',
                f'Turin {state} shRNA directly targeted RNA detection',
                'fraction of cells detecting target RNA',
                values,
                model,
                f"{len(targets)} targets, {counts['treated_cells']} treated cells and {counts['unique_controls']} unique SCR controls",
                'Raw target-gene molecule distributions in same-batch SCR controls. Prior WTC iPSC responses for the matched identities.',
                'WTC iPSC parameters frozen before accessing Turin target-gene counts.',
                'Independent Turin lab and shRNA modality. The same identities recur in both preparations. One matched batch per state.',
                files,
                'MAE',
            )
            best = min(values, key=values.get)
            row['best_point_estimate'] = dict(method=best, score=values[best])
            row['population_counts'] = counts
            row['forecast_sha256'] = {'bank': expected}
            intervals = {}
            for method, rec in records['paired'].items():
                if not math.isclose(values[method] - values[model], rec['gain'], abs_tol=1e-12) or rec[
                    'resamples'
                ] != len(targets) ** len(targets):
                    raise ValueError('Turin paired gain or resampling population differs')
                intervals[method] = dict(
                    gain=rec['gain'],
                    gain_95_interval=rec['ci95'],
                    wins=rec['wins'],
                    losses=rec['losses'],
                    ties=rec['ties'],
                    sign_p=rec['sign_p'],
                    resamples=rec['resamples'],
                )
            row['paired_target_bootstrap'] = dict(
                comparisons=intervals,
                method='All ordered n-to-the-n target resamples with discrete empirical quantiles; exact two-sided paired sign p-values.',
            )
            row['descriptive_all_wins'] = records['descriptive_all_wins']
