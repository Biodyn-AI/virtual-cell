from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_interval_sensitivity_keeps_failing_rates_out_of_conclusions():
    from review_myc_target_rna_chase_interval import interval_estimate
    from fit_human_rna_cohort_decay import STANDARDS
    samples=[{"spike_ng_each":1.,**dict.fromkeys(STANDARDS,100)} for _ in range(4)]
    accepted=interval_estimate([80,80,20,40],samples,360)
    assert accepted["eligible"]
    assert accepted["longest_minutes"]==pytest.approx(360)
    rejected=interval_estimate([80,80,11,79],samples,360)
    assert not rejected["eligible"]
    assert rejected["longest_minutes"] is None
    assert rejected["rate_spread"]>3


def test_recovery_limit_is_invariant_to_gene_identity_and_has_no_limit_above_vehicle():
    from review_myc_target_rna_chase_interval import endpoint_limits
    assert endpoint_limits({"A":{"pooled_EGF_fold":.5,"paired_EGF_folds":[.25,.30,.4],
                                    "reference_RNA_fold":1.25}},120)==pytest.approx({"A":2.})
    assert endpoint_limits({"A":{"pooled_EGF_fold":.5,"paired_EGF_folds":[1.,.5,.4],
                                    "reference_RNA_fold":1.25}},120)["A"] is None
