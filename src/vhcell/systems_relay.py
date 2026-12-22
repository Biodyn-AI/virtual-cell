"""Additional activity inputs from independently observed early time courses."""
from copy import copy

import numpy as np
from scipy import sparse

from vhcell.systems_site_cell import integrate

MODES = ('relay','replay','zero','half_step','no_enzyme','no_site','flip_enzyme',
         'flip_site','shuffle','no_native','no_feedback','no_chromatin','no_stability',
         'no_assembly','fast','slow','boost')


def project(graph,forced,support,activity,residual):
    """Use only observed sites with a consistent regulatory consequence."""
    node = graph['substrate_node']
    sign = graph['site_activity']
    n = len(graph['nodes'])
    if (activity.shape!=(len(residual),n) or residual.shape!=(len(activity),len(node))
            or support.shape!=node.shape or support.dtype!=bool
            or not np.isfinite(activity).all() or not np.isfinite(residual).all()
            or np.any(activity[0]) or np.any(residual[0])):
        raise ValueError('Unaligned latent trajectories')
    enzymes = np.flatnonzero(activity.any(0)&~np.isin(np.arange(n),forced))
    keep = support&~graph['site_conflict']&(sign!=0)&(node>=0)&~np.isin(node,forced)
    ids,rows,count = np.unique(node[keep],return_inverse=True,return_counts=True)
    orientation = sparse.csr_matrix((sign[keep]/count[rows],(rows,np.flatnonzero(keep))),
                                    shape=(len(ids),len(node)))
    curves = np.column_stack([activity[:,enzymes],(orientation@residual.T).T])
    return np.r_[enzymes,ids],curves,len(enzymes)


def sample(minutes,values,clock,half):
    times = np.asarray(clock)
    if half<=0 or minutes[0]!=0 or np.any(np.diff(minutes)<=0) or times[0]!=0:
        raise ValueError('Invalid sampling times')
    sampled = np.column_stack([np.interp(times,minutes,v) for v in values.T])
    return sampled*np.exp2(-np.maximum(times-minutes[-1],0.)/half)[:,None]


def reroute(ids,n):
    rng = np.random.default_rng(677)
    nodes,inverse = np.unique(ids,return_inverse=True)
    groups = np.isin(nodes,ids[:n])+2*np.isin(nodes,ids[n:])
    order = nodes.copy()
    for group in np.unique(groups):
        order[groups==group] = rng.permutation(nodes[groups==group])
    return order[inverse]


def propagate(model,driver,clock,ids,extra,first,mode):
    """Append input columns to the signed operator without renormalizing its old edges."""
    net,switch,sites,targets,links = model
    n,k = sites.n,len(ids)
    if (mode not in MODES or extra.shape!=(len(driver),k) or np.any((ids<0)|(ids>=n))
            or not 0<=first<=k or np.isin(ids,sites.forced).any()):
        raise ValueError('Invalid relay')
    if mode=='shuffle':
        ids = reroute(ids,first)
    signals = np.column_stack([driver,extra])
    stop = driver.shape[1]
    if mode=='no_native':
        signals[:,1:stop] = 0.
    if mode=='replay':
        signals[:,stop:] = 0.
    if mode in ('no_enzyme','flip_enzyme'):
        signals[:,stop:stop+first] *= 0 if mode=='no_enzyme' else -1
    if mode in ('no_site','flip_site'):
        signals[:,stop+first:] *= 0 if mode=='no_site' else -1

    # The parent solver uses .7 * signal @ activity. The appended entries are
    # clamped before use and have no downstream edges except these coefficients.
    weights = np.full(k,(2. if mode=='boost' else .5)/.7)
    additions = sparse.csr_matrix((weights,(ids,np.arange(k))),shape=(n,k))
    circuit = copy(sites)
    circuit.n = n+k
    circuit.forced = np.r_[sites.forced,np.arange(n,n+k)]
    circuit.signal = sparse.bmat([[sites.signal,additions],
                                  [None,sparse.csr_matrix((k,k))]],format='csr')
    circuit.feedback = sparse.vstack([sites.feedback,sparse.csr_matrix((k,sites.m))],format='csr')

    def extend(matrix):
        return sparse.hstack([matrix,sparse.csr_matrix((matrix.shape[0],k))],format='csr')

    circuit.writers = extend(sites.writers)
    circuit.erasers = extend(sites.erasers)
    cell = copy(net)
    cell.transcription = extend(net.transcription)
    cell.index = np.r_[net.index,net.index[ids]]
    kind = mode if mode in ('zero','no_assembly') else 'coupled'
    trajectories = integrate(cell,switch,circuit,targets,links,signals,clock,kind,
                             2 if mode=='half_step' else 1)
    for key in ('activity','adaptation'):
        trajectories[key] = trajectories[key][:,:n]
    return trajectories
