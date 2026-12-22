"""Cross-cohort calibration with measured-cell fits and pooled TabICLv2."""
import numpy as np

from scripts.repeat_percentile_regret import optimize


# Keep the identity of every term explicit. No prediction trained on any of
# the six historical cohorts' query labels is safe to reuse as a feature.
NAMES = """
count_observed count_distilled count_continued count_contextual count_relative count_anchored
count_limited count_starting_short count_stack count_shape count_reliability paired midpoint
full_observed full_distilled full_continued full_contextual full_count initial kernel_rank
linear_rank smooth linear residual factor_0 factor_4 factor_16 factor_64 factor_256
shared_strength separate_strength strength ridge_uniform ridge_equal tabicl_rank tabicl_centered
extra_rank_2 extra_rank_8 forest_rank_2 forest_rank_8 aligned_raw_count aligned_raw_rank
aligned_count aligned_rank cohort_extra_2 cohort_extra_8 cohort_forest_2 cohort_forest_8
cohort_ridge cohort_kernel cohort_kernel_others cohort_kernel_local cohort_boost_3 cohort_boost_6
cohort_local cohort_shared cohort_no_prior cohort_fixed cohort_joint site_rank site_count
cohort_tabicl cohort_tabicl_centered context64 context96 rank_profile latent_independent latent_joint
""".split()


def fit(history, receiving, labels):
    """Fit signed weights on the other laboratories only, with the same penalty per arm."""
    if receiving not in history or list(labels) != NAMES:
        raise ValueError('Require a receiving cohort and the 68 isolated inputs in order')
    gram = np.stack([v for k, v in history.items() if k != receiving])
    prior = np.full(len(labels), 1./len(labels))
    def solve(keep):
        cols = np.array([i for i, k in enumerate(labels) if k in keep])
        return optimize(gram, prior, keep=cols, uniform=True)[0]
    return dict(no_pooled_public=solve(set(NAMES)-{'cohort_tabicl', 'cohort_tabicl_centered'}),
                no_adaptation=solve(set(NAMES)-{'site_rank', 'site_count', 'context64', 'context96'}),
                pair_only=solve({'cohort_tabicl_centered', 'site_rank'}),
                expanded=solve(NAMES))
