"""Combine turnover, measurement reliability and statistical forecasts for RNA retention."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from repeat_hek_doubling import excluded_context
from repeat_hek_read_kinetics import clearance, fit_clearance, select_weights


def regressions(x, y, query, *, include_neighbor=False):
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=20)),
        "boost": HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=15,
                    max_iter=100, min_samples_leaf=24, early_stopping=False, random_state=116),
        "extra": ExtraTreesRegressor(n_estimators=64, min_samples_leaf=5, n_jobs=1, random_state=116),
    }
    if include_neighbor:
        models["neighbor"] = make_pipeline(StandardScaler(), KNeighborsRegressor(
            n_neighbors=min(15, len(y)), weights="distance"))
    return {name: model.fit(x, y).predict(query) for name,model in models.items()}


def components(packet, training, query, stage):
    """Fit on known four-hour labels and evaluate a separate query at its actual clock."""
    observed = packet["four_y"][training]
    fitted = tuple(packet[name][training] for name in ("four_recent", "rate", "four_median"))
    inputs = tuple(packet[name][query] for name in (stage+"_recent", "rate", stage+"_median"))
    hours = 2. if stage == "four" else 4.
    terms = {}
    parameters = {}
    for name, gene, background in (("kinetic",True,True), ("no_gene_term",False,True),
                                   ("no_background",True,False)):
        params = fit_clearance(*fitted, 2., observed, use_gene_rate=gene, use_background=background)
        terms[name] = clearance(*inputs, hours, params)
        parameters[name] = params
    estimates = regressions(packet["four_x"][training], observed/packet["four_scale"][training],
                            packet[stage+"_x"][query])
    for name, values in estimates.items():
        terms[name] = np.clip(packet[stage+"_scale"][query]*values, 0, 1)
    terms["trees"] = (terms["boost"]+terms["extra"])/2
    terms["variance"] = packet[stage+"_variance"][query]
    return terms, parameters


def blend_matrix(fields, names):
    return np.column_stack([fields[name] for name in names])


STATISTICAL = ("ridge", "boost", "extra")
AUGMENTATION = ("kinetic", "no_gene_term", "no_background", "trees", "variance")


def cross_fitted_components(packet, training):
    """Construct historical features without using the target row's chromosome group."""
    folds = packet["fold"][training]
    historical = {}
    for group in np.unique(folds):
        held = folds == group
        predictions, _ = components(packet, training[~held], training[held], "four")
        for name, values in predictions.items():
            historical.setdefault(name, np.full(len(training), np.nan))[held] = values
    return historical


def nested_augmented_predictions(packet, training, historical):
    """Keep the validation chromosomes out of both levels of the statistical challenger."""
    folds = packet["fold"][training]
    groups = np.unique(folds)
    if len(groups) < 3:
        raise ValueError("Fully nested predictions require three historical groups")
    outputs = {mode: np.empty((len(training), len(STATISTICAL))) for mode in ("direct", "residual")}
    held_features = blend_matrix(historical, AUGMENTATION)
    for group in groups:
        held = folds == group
        inner_train = training[~held]
        # A feature on an inner-training row must exclude both its own group and
        # the group being validated. This also applies to the residual response.
        inner_terms = cross_fitted_components(packet, inner_train)
        scale = packet["four_scale"][inner_train]
        held_scale = packet["four_scale"][training[held], None]
        x = np.column_stack([packet["four_x"][inner_train], blend_matrix(inner_terms, AUGMENTATION)/scale[:, None]])
        # The outer cross-fit already excluded this entire validation group when
        # it computed these particular features and anchors.
        q = np.column_stack([packet["four_x"][training[held]], held_features[held]/held_scale])
        target = packet["four_y"][inner_train]
        for mode, output in outputs.items():
            y = target if mode == "direct" else target - inner_terms["kinetic"]
            center = 0 if mode == "direct" else historical["kinetic"][held, None]
            estimates = regressions(x, y/scale, q)
            output[held] = np.clip(center + held_scale * blend_matrix(estimates, STATISTICAL), 0, 1)
    return outputs


def fit_scope(packet, outer, scope, query, stage):
    if stage not in ("four", "eight"):
        raise ValueError("Unrecognized forecast time")
    valid = np.isfinite(packet["four_y"])
    train = excluded_context(packet["genes"], packet["site"], packet["fold"], valid, outer, scope)
    folds = packet["fold"][train]
    if len(np.unique(folds)) < 2:
        raise ValueError("Nested weighting requires at least two historical chromosome groups")
    historical = cross_fitted_components(packet, train)
    nested = nested_augmented_predictions(packet, train, historical) if len(np.unique(folds)) >= 3 else {}
    learned, params = components(packet, train, query, stage)
    y = packet["four_y"][train]
    candidate = ("kinetic", "variance", "trees")
    weights = select_weights(blend_matrix(historical, candidate), y)
    fields = dict(learned)
    fields["kinetic_mixture"] = blend_matrix(learned, candidate) @ weights
    # Remove the background only from the kinetic law, then refit the complete
    # mixture on the same historical folds, grid, variance forecast and trees.
    without_background = ("no_background", "variance", "trees")
    ablated_weights = select_weights(blend_matrix(historical, without_background), y)
    fields["kinetic_mixture_without_background"] = blend_matrix(learned, without_background) @ ablated_weights
    for excluded in candidate:
        pair = tuple(name for name in candidate if name != excluded)
        old = blend_matrix(historical, pair)
        grid = np.linspace(0, 1, 11)
        w = min(grid, key=lambda a: np.abs(a*old[:,0]+(1-a)*old[:,1]-y).mean())
        fields["without_"+excluded] = w*learned[pair[0]]+(1-w)*learned[pair[1]]
    statistical = STATISTICAL
    stat_weights = select_weights(blend_matrix(historical, statistical), y)
    fields["statistical_mixture"] = blend_matrix(learned, statistical) @ stat_weights
    # All augmented competitors get cross-fitted kinetic estimates for their
    # historical examples and the fitted counterpart for their held examples.
    extra = AUGMENTATION
    scale = packet["four_scale"][train]
    query_scale = packet[stage+"_scale"][query]
    x = np.column_stack([packet["four_x"][train], blend_matrix(historical, extra)/scale[:,None]])
    q = np.column_stack([packet[stage+"_x"][query], blend_matrix(learned, extra)/query_scale[:,None]])
    for residual in (False,True):
        anchor = historical["kinetic"] if residual else 0
        center = learned["kinetic"] if residual else 0
        mode = "residual" if residual else "direct"
        scaled_y = (y-anchor)/scale
        for name, values in regressions(x, scaled_y, q, include_neighbor=True).items():
            fields[name+"/"+mode] = np.clip(center+query_scale*values, 0, 1)
        # Competitors can also learn a combination of the three statistical models
        # after they have all been given the cross-fitted kinetic predictions.
        statistical_oof = np.empty((len(train), len(statistical)))
        for inner in np.unique(folds):
            within = folds == inner
            estimates = regressions(x[~within], scaled_y[~within], x[within])
            initial = historical["kinetic"][within, None] if residual else 0
            statistical_oof[within] = np.clip(initial + scale[within, None] *
                                               blend_matrix(estimates, statistical), 0, 1)
        mixed = select_weights(statistical_oof, y)
        final_estimates = blend_matrix(fields, [n+"/"+mode for n in statistical])
        fields["augmented_statistical_mixture/"+mode] = final_estimates @ mixed
        # If fewer than three training groups exist, reserve all validation
        # labels by using fixed equal weights. The registered comparator above
        # and both final fitted regressions use their original budgets.
        nested_weights = select_weights(nested[mode], y) if nested else np.full(3, 1/3)
        fields["nested_augmented_statistical_mixture/"+mode] = final_estimates @ nested_weights
    if any(not np.isfinite(a).all() for a in fields.values()):
        raise ValueError("Incomplete fitted forecasts")
    return dict(fields=fields, context=train, weights=weights, statistical_weights=stat_weights,
                parameters=params, native_x=x, native_y=np.column_stack([y/scale,(y-historical["kinetic"])/scale]),
                native_q=q, query_center=learned["kinetic"], query_scale=query_scale)
