"""Separate changes in laboratory balance from changes in support coverage."""
import numpy as np
from scripts.repeat_viability_joint import weights


def mass(rows, info, pooled, share):
    """Mix the full and both-matches training measures after normalizing each one."""
    sites, pairs = rows['site'], rows['pair']
    if (info.shape != (len(sites),3,3,12) or not np.isfinite(info).all()
            or pairs.shape != sites.shape or share not in (0., .5, 1.)):
        raise ValueError('Require aligned context and a registered share')
    # The effective counts depend on the neighbors, never the dose position.
    complete = (info[:,0,0,2] > 0) & (info[:,0,0,10] > 0)
    if set(sites[complete]) != set(sites):
        raise ValueError('Every laboratory needs support with both types of matches')

    def allocation(keep):
        out = np.zeros(len(sites))
        if pooled:
            joint = np.column_stack((sites[keep],pairs[keep]))
            _, labels = np.unique(joint,axis=0,return_inverse=True)
            out[keep] = weights(labels,sites[keep],balance=False)
        else:
            out[keep] = weights(pairs[keep],sites[keep])
        return out

    return (1.-share)*allocation(np.ones(len(sites),dtype=bool))+share*allocation(complete)
