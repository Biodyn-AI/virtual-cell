"""Panel-impact summaries must count every eligible gene exactly once."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_regulated_rna_impact import summarize_group


def test_summary_balances_genes_and_suppresses_tiny_model_differences():
    def scores(error):
        return dict(mae_log2=error, direction_correct_0p1=3)
    genes = {
        'A': {'background': scores(.4), 'candidate': scores(.2), 'no_change': scores(.3)},
        'B': {'background': scores(.1), 'candidate': scores(.1002), 'no_change': scores(.3)},
        'C': {'background': scores(.1), 'candidate': scores(.2), 'no_change': scores(.3)},
        'MYC': {'background': scores(2.), 'candidate': scores(0.), 'no_change': scores(.3)},
    }
    summary = summarize_group(genes, ['A', 'B', 'C'])
    assert summary['n_genes'] == 3 and summary['n_post_dose_points'] == 15
    assert summary['methods']['candidate']['macro_mae_log2'] == pytest.approx(.5002 / 3)
    assert summary['methods']['candidate']['lower_mae_than_no_change'] == 3
    assert summary['methods']['candidate']['direction_correct_0p1'] == 9
    assert summary['methods']['candidate']['materially_better_than_background'] == ['A']
    assert summary['methods']['candidate']['materially_worse_than_background'] == ['C']


def test_saved_panel_scores_every_eligible_measurement_and_uses_shared_cohort():
    import json
    import math
    from statistics import mean

    root = Path(__file__).resolve().parents[1]
    panel = json.loads((root / 'results/gse69822_regulated_rna_module_impact.json').read_text())
    reference = json.loads((root / 'results/gse69822_regulated_rna_score.json').read_text())
    genes = panel['genes']
    assert set(genes) == set(reference['genes']) and len(genes) == 24
    assert all(fold is None for fold in genes['ERBB4']['forecast_fold'].values())
    withheld = set(genes) - {'ERBB4', 'FOS', 'MYC', 'DUSP6'}
    summary = panel['summaries']['excluding_DUSP6_FOS_MYC']
    assert (summary['n_genes'], summary['n_post_dose_points']) == (20, 100)
    for model in panel['variants']:
        errors = []
        for gene in withheld:
            actual = reference['genes'][gene]['fold']
            predicted = genes[gene]['forecast_fold'][model]
            assert genes[gene]['observed_fold'] == actual
            assert len(predicted) == len(actual) == 6 and predicted[0] == actual[0] == 1
            gene_errors = [abs(math.log2(predicted[i] / actual[i])) for i in range(1, 6)]
            assert genes[gene]['scores'][model]['mae_log2'] == pytest.approx(mean(gene_errors))
            errors.extend(gene_errors)
        assert summary['methods'][model]['macro_mae_log2'] == pytest.approx(mean(errors))
