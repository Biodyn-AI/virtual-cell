import gzip
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def test_standalone_prediction_reproduces_all_frozen_gene_scores_without_recipient_inputs():
    from predict_metabolic_fitness import predict

    with gzip.open(ROOT / 'results/mcf10a_metabolic_essentiality_multitask.json.gz', 'rt') as stream:
        sealed = json.load(stream)
    coefficients = json.loads((ROOT / 'results/metabolic_fitness_coefficients.json').read_text())
    for method, coefficients_by_line in coefficients.items():
        assert coefficients_by_line == sealed['donor_calibration'][method]['fits']
    for gene in sealed['donor_calibration']['donor_only']['scores']:
        row = sealed['rows'][gene]
        scores = predict(coefficients, row['MCF7'], row['CAL_120'], row['human2']['loss'], row['context']['loss'])
        for method, score in scores.items():
            assert score == pytest.approx(sealed['donor_calibration'][method]['scores'][gene], abs=1e-14, rel=0)


@pytest.mark.parametrize('inputs', [(0, float('nan'), 0., 0.), (-1, 1, -.1, 0.), (-1, 1, 0., 1.1)])
def test_invalid_donor_or_biomass_measurements_are_rejected(inputs):
    from predict_metabolic_fitness import predict

    with pytest.raises(ValueError):
        predict({}, *inputs)
