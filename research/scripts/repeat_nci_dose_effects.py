"""Mask historical dose summaries without changing the network dimensions."""
import numpy as np


def mask(values, names, arm):
    """Retain the original 76 features and one subset of the 25 additions."""
    pair = [f'pair_delta_{i}{j}' for i in range(3) for j in range(3)]
    agents = [f'{axis}_{kind}_{part}' for kind in ('overall','date') for axis in 'ab'
              for part in ('evidence','effect_0','effect_1','effect_2')]
    if (values.ndim != 2 or values.shape[1] != len(names) or list(names[76:]) != pair+agents
            or arm not in ('agents','pairs','dates','overall')):
        raise ValueError('Unrecognized historical effects or input columns')
    keep = {'agents':agents, 'pairs':pair, 'dates':agents[8:], 'overall':agents[:8]}
    included = np.isin(names, keep[arm])
    included[:76] = True
    return np.where(included, values, 0.)
