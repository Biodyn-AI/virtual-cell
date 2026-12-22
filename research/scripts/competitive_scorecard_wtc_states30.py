"""Display frozen cross-state RNA forecasts on their registered panels and scales."""
import numpy as np


def add_rows(load, add):
    for state, label in [('cm', 'cardiomyocytes'), ('npc', 'neural progenitors')]:
        prefix = f'competitive_wtc_states30_{state}_'
        observed_file = prefix + 'observed.json.gz'
        observed = load(observed_file)
        inputs = 'Prior WTC11 iPSC measurements of the same intervention and local untreated controls.'
        fit = 'Four stem-cell libraries supplied source effects and replicate-based shrinkage.'
        evaluation = ('Sealed before measuring the receiving treated RNA. Four sequencing libraries, '
                      'same source laboratory and donor line. Paired intervals resample interventions.')
        group = dict(evaluated_cells=observed['eligible_cells'], libraries=len(observed['controls']),
                     control_cells=sum(observed['controls'].values()))
        for suffix, experiment, metric, field in [
            ('source_mae', 'source_scores', 'MAE', 'mae'),
            ('source_association', 'source_scores', 'Matched correlation advantage', 'association'),
            ('hybrid', 'hybrid_scores', 'MAE', 'mae'),
            ('held_intervention', 'oof_scores', 'MAE', 'mae'),
        ]:
            report_file = prefix + experiment + '.json.gz'
            report = load(report_file)
            if report['measured_sha256'] != observed['observed_sha256']:
                raise ValueError('RNA score uses a different receiving observation array')
            methods = report['reports']['h1_depth']
            method = report['candidate']
            estimates = {'unchanged': methods['unchanged'][field],
                         **{k: v[field] for k, v in methods.items()}}
            files = [report_file, observed_file]
            extra_inputs, training = inputs, fit
            if suffix == 'hybrid':
                extra_inputs += ' Matched group sizes and the entire local untreated-cell expression distribution.'
                training += ' The fixed sum adds the matched control bootstrap measurement forecast.'
                sampling_file = f'competitive_wtc_transfer30_{state}_sampling_scores.json.gz'
                sampling = load(sampling_file)
                if (report['targets'] != sampling['targets'] or report['genes'] != sampling['genes'] or
                        report['measured_sha256'] != sampling['observed_sha256']):
                    raise ValueError('Control sampling and hybrid axes do not match')
                files.append(sampling_file)
                for name, r in sampling['methods'].items():
                    if name not in ('unchanged', 'resampled'):
                        estimates['sampling_' + name] = r['mae']
            if suffix == 'held_intervention':
                extra_inputs = 'KOLF donor profiles and iPSC calibration using other target identities.'
                training = 'The held intervention was excluded from its entire iPSC training fold.'
            row = add(f'wtc30_{state}_{suffix}', f'WTC11 {label}, downstream RNA, {suffix.replace("_", " ")}',
                      'mean single-cell natural log1p change' if field == 'mae' else 'correlation difference',
                      estimates, method, dict(interventions=len(report['targets']), genes=report['genes'], **group),
                      extra_inputs, training, evaluation, files, metric)
            interval = field + '_interval'
            row['forecast_sha256'] = report['forecast_sha256']
            comparisons = {k: dict(gain=r[field+'_gain'], gain_95_interval=r[interval])
                           for k, r in methods.items() if k != method}
            if suffix == 'hybrid':
                targets = report['targets']
                draws = np.random.default_rng(302611).integers(len(targets), size=(10000, len(targets)))
                for name, r in sampling['methods'].items():
                    if name not in ('unchanged', 'resampled'):
                        delta = np.array([r['per_target_mae'][t] for t in targets]) - methods[method]['target_mae']
                        comparisons['sampling_'+name] = dict(gain=float(delta.mean()),
                            gain_95_interval=np.quantile(delta[draws].mean(1), [.025,.975]).tolist())
            uncertainty = 'paired_target_bootstrap' if field == 'mae' else 'paired_target_jackknife'
            row[uncertainty] = dict(comparisons=comparisons)

        original_file, audit_file = prefix + 'direct_scores.json.gz', prefix + 'direct_loss_audit.json.gz'
        original, audit = load(original_file), load(audit_file)
        if (original['targets'] != audit['targets'] or original['forecast'] != audit['forecast']
                or original['measured'] != audit['measured']):
            raise ValueError('Direct-transcript scores do not use the original frozen predictions and targets')
        model = audit['candidate']
        row = add(f'wtc30_{state}_direct_detection', f'WTC11 {label}, detectable directly targeted RNA',
                  'fraction of cells', {k:v['mae'] for k,v in audit['methods'].items()}, model,
                  dict(interventions=len(audit['targets']), **group), inputs,
                  'Fit a target-specific retained molecule fraction on iPSCs. Use untreated receiving counts '
                  'to calculate the probability that at least one target molecule remains detectable.',
                  evaluation + ' Two source-transfer comparators and complete loss were added after scoring.',
                  [original_file, audit_file, observed_file])
        row['forecast_sha256'] = original['forecast']
        row['paired_target_bootstrap'] = dict(draws=10000, comparisons=audit['methods'])
