"""Add two held-intervention, directly targeted RNA detection comparisons to the scorecard."""

import math


def add_rows(load, add):
    base = 'competitive_wtc_direct_reserve30_'
    common = [base + 'preoutcome.json', base + 'frozen.json.gz', base + 'primary_model.json.gz']
    physical, registered, fit = [load(f) for f in common]
    if physical['model'] != registered['model']:
        raise ValueError('Earlier external receipt and registered direct model differ')
    for state, label in [('cm', 'cardiomyocytes'), ('npc', 'neural progenitors')]:
        filename = base + state + '_scores.json.gz'
        data = load(filename)
        target = data['candidate']
        if (
            data['forecasts'] != registered['states'][state]['forecasts']
            or data['forecasts'] != physical['states'][state]
            or data['targets'] != registered['states'][state]['targets']
            or set(data['targets']) - set(fit['reserved'])
        ):
            raise ValueError('Forecasts, identities or dates are inconsistent')
        band = data['bands']
        prior = band['calibration']
        if set(prior['targets']).intersection(data['targets']) or prior != fit['calibration'][state]:
            raise ValueError('Prediction-band calibration contains a held outcome')
        scores = {k: v['mae'] for k, v in data['models'].items()}
        best = data['best']
        paired = data['models'][best]
        if not math.isclose(scores[best] - scores[target], paired['gain'], abs_tol=1e-12):
            raise ValueError('Stored and recalculated paired detection gains differ')
        row = add(
            'wtc_direct_reserve30_' + state,
            'Reserved CRISPRi identities, own-transcript detection in ' + label,
            'absolute fraction of cells with any target-gene RNA',
            scores,
            target,
            {
                'held_interventions': len(data['targets']),
                'original_calibration_interventions': prior['n'],
            },
            'Matched earlier iPSC treated and local control measurements for the same guide plus recipient '
            'non-targeting cells and group sizes. Unchanged and zero controls require less prior information.',
            'Exact-symbol target rates fitted only in iPSCs. Six newly registered targets with zero '
            'source-control expression used the fixed shared fallback. The original 58 fits stayed fixed.',
            'Both receiving forecast banks were backed up before extracting target detection for these '
            'reserved identities. Known same-laboratory WTC11 experiments. Each point error weights targets equally.',
            [*common, filename],
            'MAE',
        )
        row['paired_target_bootstrap'] = {
            'draws': data['paired_bootstrap_draws'],
            'comparator': best,
            'gain': paired['gain'],
            'gain_95_interval': paired['interval'],
        }
        row['prediction_band'] = {
            k: band[k]
            for k in ('level', 'covered', 'n', 'proportion', 'mean_width', 'interval', 'missed')
        }
        row['prediction_band']['calibration_state'] = state
        row['prediction_band']['calibration_target_count'] = prior['n']
        row['forecast_sha256'] = {'point_and_bounds': data['forecasts'], 'model': physical['model']}
