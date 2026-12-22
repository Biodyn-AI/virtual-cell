"""Refit the RNA priors inside the outer chromosome split used for the second stage."""
import numpy as np
from repeat_hek_doubling import excluded_context
from repeat_hek_doubling_issue import train_models


def local_tree_mean(x, y, query):
    return train_models(x, y, query)["tree_mean"]


def nested_priors(packet, outer_fold, estimate_tree=local_tree_mean):
    """Exclude the outer test chromosomes from both levels of historical calibration."""
    folds, sites = packet["fold"], packet["site"]
    response = packet["four_y"]
    features, scale = packet["four_x"], packet["four_scale"]
    base_column = packet["physical_names"].tolist().index("variance_shrinkage")
    physical = packet["four_center"][:, base_column]
    priors = packet["four_priors"].copy()
    tree_column = packet["prior_names"].tolist().index("tree_prior")
    adjusted_column = packet["prior_names"].tolist().index("adjusted_physics")
    contexts = {}
    historical = np.isfinite(response) & (folds != outer_fold)
    for site in np.unique(sites):
        for inner_fold in np.unique(folds):
            query = (sites == site) & (folds == inner_fold)
            # A training row must also exclude its own chromosomes. The evaluation
            # rows already lie in the outer fold, so excluding it once suffices.
            train = excluded_context(packet["genes"], sites, folds, historical, inner_fold, site)
            if not len(train):
                raise ValueError("No earlier data outside the nested chromosome groups")
            contexts[site, int(inner_fold)] = train
            offset = np.median((response[train] - physical[train]) / scale[train])
            priors[query, adjusted_column] = np.clip(physical[query] + scale[query]*offset, 0, 1)
            scaled = estimate_tree(features[train], response[train] / scale[train], features[query])
            priors[query, tree_column] = np.clip(scale[query]*scaled, 0, 1)
    return priors, contexts
