"""Transfer the earlier delayed-RNA model to HEK293T per-base washout counts."""
import numpy as np

from repeat_rna_three_clock import assay_fit, check_inputs, posterior_forecast
from repeat_rna_washout_history import retention


def three_clock_forecasts(counts, rate, source_count, fold):
    """Forecast hour eight from hours zero, two and four on held chromosomes."""
    check_inputs(counts, rate, 2.)
    if np.shape(source_count) != (len(rate),) or np.shape(fold) != (len(rate),):
        raise ValueError("The source support and fold must align with the counts")
    fraction = (counts[..., 0] + .5)/(counts[..., 1] + 1.)
    first, middle, last = fraction.T
    fields = dict(persistence=last.copy(), whole_exponential=last**2/first,
                  recent_exponential=last**3/middle**2, recent_linear=last+2*(last-middle),
                  external_rate=last*np.exp(-4*rate))
    fits = {}
    for held in np.unique(fold):
        query = fold == held
        reference = (~query) & (source_count == 2) & (counts[..., 1] >= 100).all(axis=1)
        if reference.sum() < 20:
            raise ValueError("The held fold leaves fewer than 20 independent references")
        fits[str(held)] = {}
        typical = np.median(rate[reference])
        for tag in ('delayed', 'instant'):
            scale, clearance, residual, singular = assay_fit(
                counts[reference], rate[reference], 2., instant=tag == 'instant')
            fits[str(held)][tag] = dict(genes=int(reference.sum()), scale=scale,
                clearance_half_hours=float(np.log(2)/clearance),
                median_log_residuals=residual, jacobian_singular_values=singular)
            for name in (('delayed', 'omit_middle', 'shared_rate') if tag == 'delayed' else ('instant',)):
                prior = np.full(query.sum(), typical) if name == 'shared_rate' else rate[query]
                forecast = posterior_forecast(counts[query], prior, 2., scale, clearance,
                                              width=.75, cap=160, nodes=17, late_only=name == 'omit_middle')
                fields.setdefault(name, np.empty(len(rate)))[query] = forecast['median']
            if tag == 'delayed':
                # This comparator uses the measured last level directly and changes
                # only the forward survival ratio implied by the fitted physics.
                r = rate[query]*scale
                fields.setdefault('delayed_last_level', np.empty(len(rate)))[query] = (
                    last[query]*retention(8., r, clearance)/retention(4., r, clearance))
    missing = counts[:, 2, 1] == 0
    for name, values in fields.items():
        fields[name] = np.where(missing, middle*np.exp(-6*rate), np.clip(values, 0., 1.))
    return fields, fits
