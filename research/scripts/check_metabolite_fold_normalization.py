"""Test whether one unknown bulk normalization factor explains the residuals."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.metabolite_fold_normalization import compare_fold_scales


def main():
    filenames = ('egf_glycolysis_metabolomics_score','dusp6_feedback','dusp6_feedback_with_pkm2')
    blobs = [(ROOT/'results'/f'{name}.json').read_bytes() for name in filenames]
    study, *models = map(json.loads,blobs)
    report = dict(input_sha256={n:sha256(b).hexdigest() for n,b in zip(filenames,blobs)},
                  residual_sign='observed minus predicted log2 fold', anchor='ATP',
                  biological_runs=2, posthoc_scale_diagnostic=True, records=[])
    for model_name, model in zip(filenames[1:],models):
        by_dose = {r['dose_nM']:r for r in model['cases']}
        for ix,hour in enumerate((24,48)):
            states = [by_dose[dose]['metabolic_states'][ix] for dose in (1.56,0.)]
            predictions = {n:states[0][j]/states[1][j] for j,n in enumerate(model['metabolic_state_names'])
                           if n in study['comparisons']}
            if len(predictions) != 9:
                raise ValueError('The experiment maps to nine metabolites')
            for run in range(2):
                obs = {n:study['comparisons'][n][str(hour)]['observed_run_folds'][run] for n in predictions}
                without_pep = {n:v for n,v in obs.items() if n != 'PEP'}
                report['records'].append(dict(model=model_name, hour=hour, biological_run=run+1,
                    measured_FBP_to_ATP_fold=obs['F16BP']/obs['ATP'],
                    modeled_FBP_to_ATP_fold=predictions['F16BP']/predictions['ATP'],
                    measured_3PG_to_ATP_fold=obs['ThreePG']/obs['ATP'],
                    modeled_3PG_to_ATP_fold=predictions['ThreePG']/predictions['ATP'],
                    all_nine=compare_fold_scales(obs,predictions,'ATP'),
                    excluding_PEP=compare_fold_scales(without_pep,{n:predictions[n] for n in without_pep},'ATP')))
    with (ROOT/'results/metabolite_fold_normalization.json').open('x') as f:
        json.dump(report,f,allow_nan=False,separators=(',',':'))
        f.write('\n')


if __name__=='__main__':
    main()
