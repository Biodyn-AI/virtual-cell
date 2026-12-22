"""Use two measured RNA rates while reducing dependence of precision on the rate itself."""

import numpy as np
from scipy.special import expit

from repeat_rna_counting_precision import fit_variance_floor, log_counting_variance


def adjusted_pool(train, query, hours, mode='adjusted'):
    """Fit the precision correction from two reference libraries without target rates."""
    modes = {'adjusted', 'no_slope', 'no_floor', 'raw_no_floor', 'omit_depth',
             'pulse_curve', 'depth_only'}
    if mode not in modes:
        raise ValueError(f'Unknown precision control {mode}')
    rates, depth, se = train.transpose(2, 0, 1)
    difference = rates[:, 0]-rates[:, 1]
    log_depth = np.log(depth[:, 0]/depth[:, 1])
    log_se = np.log(se[:, 0]/se[:, 1])
    parts = [np.ones(len(train)), difference]
    if mode != 'omit_depth':
        parts.append(log_depth)
    coefficients = np.linalg.lstsq(np.column_stack(parts), log_se, rcond=None)[0]
    beta = coefficients[1] if mode in {'adjusted', 'no_floor', 'omit_depth'} else 0.

    def log_variance(observations):
        rates, depth, se = observations.transpose(2, 0, 1)
        mean = rates.mean(axis=1, keepdims=True)
        if mode == 'depth_only':
            return -np.log(depth)
        if mode == 'pulse_curve':
            # Use the same gene rate for both pulses, retaining library-specific
            # excess measurement noise in their released standard errors.
            return (2*np.log(se) + log_counting_variance(mean, depth, hours)
                    - log_counting_variance(rates, depth, hours))
        return 2*(np.log(se)-beta*(rates-mean))

    first = log_variance(train)
    second = log_variance(query)
    train_total = np.logaddexp(first[:, 0], first[:, 1])
    query_total = np.logaddexp(second[:, 0], second[:, 1])
    if mode in {'no_floor', 'raw_no_floor'}:
        fraction = 1.
    else:
        centered = difference-np.median(difference)
        _, fraction = fit_variance_floor(train_total, centered, query_total)
    # Normalize the pair variance on the calibration scale and split the
    # variable part between measurements. The first rate's inverse-variance
    # weight equals the second rate's share of their total variance.
    scale = np.exp(np.clip(query_total-np.median(train_total), -12., 12.))
    variable = fraction*scale
    second_share = expit(second[:, 1]-second[:, 0])
    weight = ((1.-fraction)/2 + variable*second_share) / (1.-fraction + variable)
    values = query[:, :, 0]
    forecast = weight*values[:, 0]+(1.-weight)*values[:, 1]
    return forecast, dict(rate_slope=float(beta), fraction=float(fraction),
                          median_first_weight=float(np.median(weight)),
                          regression=coefficients.tolist())
