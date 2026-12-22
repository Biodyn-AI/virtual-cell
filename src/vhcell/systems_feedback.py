"""Bound recurrent gain while preserving feed-forward signaling and translation demand."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .systems_cell import Circuit, MODES


def _components(net):
    # Rows are receivers. Reversing all edges leaves strong components unchanged.
    n = len(net.nodes)
    supply = n+len(net.genes)
    i,j = net.signals.nonzero()
    keep = ~np.isin(i,net.clamps)
    genes,regulators = net.regulation.nonzero()
    panel = np.flatnonzero(net.mass)
    rows = np.concatenate((i[keep], n+genes, net.recipients, net.recipients,
                           np.full(len(panel),supply)))
    cols = np.concatenate((j[keep], regulators, n+net.feedback,
                           np.full(len(net.recipients),supply), n+panel))
    graph = coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(supply+1,supply+1))
    return connected_components(graph,directed=True,connection='strong')[1]


def _bound(matrix, targets, sources, cap, clamps, global_cap):
    rows = np.repeat(np.arange(matrix.shape[0]),np.diff(matrix.indptr))
    internal = (targets[rows]==sources[matrix.indices] if not global_cap
                else ~np.isin(matrix.indices,clamps))
    selected = rows[internal]
    def norms():
        return np.bincount(selected,weights=abs(matrix.data[internal]),minlength=matrix.shape[0])
    before = norms()
    matrix.data[internal] *= cap/np.maximum(cap,before[selected])
    after = norms()
    if not after.max() <= cap+1.e-12:
        raise ArithmeticError('Recurrent gain exceeds budget')
    return dict(internal=int(internal.sum()),changed=int((before[selected]>cap).sum()),
                max_before=float(before.max()),max_after=float(after.max()))


def bounded_circuit(evidence, mode='full'):
    """Build fresh coefficient matrices. Preserve topology in deletion controls."""
    if mode not in (*MODES,'global_cap'):
        raise ValueError('Unknown variant')
    net = Circuit(evidence)
    rng = np.random.default_rng(594)
    if mode=='shuffle_signals':
        net.signals = net.signals[rng.permutation(len(net.nodes))]
    if mode=='shuffle_targets':
        net.regulation = net.regulation[rng.permutation(len(net.genes))]
    labels = _components(net)
    sizes = np.bincount(labels)
    n = len(net.nodes)
    info = dict(components=len(sizes),largest_component=int(sizes.max()),
                translation_component=int(sizes[labels[-1]]))
    for name,targets,limit in (('signals',labels[:n],.55),('regulation',labels[n:-1],.20)):
        info[name] = _bound(getattr(net,name),targets,labels[:n],limit,
                            net.clamps,mode=='global_cap')
    return net,info
