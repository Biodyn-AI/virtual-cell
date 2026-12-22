import numpy as np


def test_outer_chromosome_labels_cannot_change_training_or_evaluation_priors():
    from repeat_hek_nested_sisters import nested_priors

    n = 48
    rows = np.arange(n)
    packet = dict(fold=rows % 4, site=np.where(rows < 24, "Munich", "SanDiego"),
                  genes=np.array([f"g{i}" for i in rows % 24]), four_x=rows[:, None] / n,
                  four_y=(rows + 1.) / (n+1), four_scale=np.full(n, .5),
                  four_center=(rows / (2*n))[:, None], physical_names=np.array(["variance_shrinkage"]),
                  prior_names=np.array(["tree_prior", "last_level", "adjusted_physics"]),
                  four_priors=np.full((n, 3), .2))
    def mean_tree(train_features, scaled_response, query_features):
        return np.full(len(query_features), scaled_response.mean())
    original, contexts = nested_priors(packet, 1, mean_tree)
    assert len(contexts) == 8
    for (site, inner), training in contexts.items():
        assert np.all(packet["site"][training] == site)
        assert not {1, inner}.intersection(packet["fold"][training])
    changed = dict(packet, four_y=packet["four_y"].copy())
    changed["four_y"][packet["fold"] == 1] = 100
    after, _ = nested_priors(changed, 1, mean_tree)
    np.testing.assert_array_equal(original, after)
    # No earlier estimate should change merely because another prior was refitted.
    np.testing.assert_array_equal(after[:, 1], packet["four_priors"][:, 1])
