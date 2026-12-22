"""Contractive signed activity with a slow opposing arm and human RNA clocks."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .systems_cell import INPUTS


MODES = ('full', 'nonadaptive', 'homogeneous', 'direct_only', 'shuffle_targets',
         'shuffle_signals', 'no_erk', 'no_akt', 'zero', 'standard', 'half_step')


def _row_sum(matrix):
    return np.asarray(abs(matrix).sum(axis=1)).ravel()


def _matrix(edges, targets, columns):
    rows = {g: i for i, g in enumerate(targets)}
    matrix = csr_matrix((list(edges.values()), ([rows[b] for a, b in edges],
                                                 [columns[a] for a, b in edges])),
                        shape=(len(rows), len(columns)), dtype=np.float64)
    if not np.isfinite(matrix.data).all() or np.any(matrix.data == 0):
        raise ValueError('Require finite nonzero signed edges')
    return matrix


def _scaled(matrix, coefficient):
    """Keep fractional priors for sets with total absolute weight below one."""
    weight = coefficient/np.maximum(1., _row_sum(matrix))
    return matrix.multiply(weight[:, None]).tocsr()


@dataclass(frozen=True)
class Network:
    genes: tuple
    nodes: tuple
    clamps: np.ndarray
    signal: csr_matrix
    transcription: csr_matrix
    delay: np.ndarray
    rna_half: np.ndarray
    protein_half: np.ndarray
    max_recurrent: float
    max_signal: float
    max_transcription: float


def compile_network(evidence, mode='full'):
    """Split kinase inputs from recurrent edges before normalizing each recipient."""
    if mode not in MODES or not evidence.transcription:
        raise ValueError('Require a registered mode and at least one transcriptional target')
    genes = tuple(sorted({b for a, b in evidence.transcription}))
    nodes = tuple(sorted(set(INPUTS) | {g for link in evidence.signaling for g in link}
                         | {a for a, b in evidence.transcription}))
    index = {g: i for i, g in enumerate(nodes)}
    clamps = np.array([index[g] for g in INPUTS])
    direct, internal = {}, {}
    for (a, b), coefficient in evidence.signaling.items():
        if b not in INPUTS:
            target = direct if a in INPUTS else internal
            target[a, b] = coefficient
    inputs = _matrix(direct, nodes, index)
    recurrent = _matrix(internal, nodes, index)
    mixed = (_row_sum(inputs) > 0) & (_row_sum(recurrent) > 0)
    inputs = _scaled(inputs, np.where(mixed, .5, 1.))
    recurrent = _scaled(recurrent, np.where(mixed, .5, .65))
    signal = inputs if mode == 'direct_only' else inputs + recurrent
    transcription = _scaled(_matrix(evidence.transcription, genes, index), 1.)
    rng = np.random.default_rng(601)
    if mode == 'shuffle_targets':
        transcription = transcription[rng.permutation(len(genes))]
    free = np.ones(len(nodes), dtype=bool)
    free[clamps] = False
    if mode == 'shuffle_signals':
        order = np.arange(len(nodes))
        order[free] = rng.permutation(order[free])
        signal = signal[order]
    limits = tuple(float(_row_sum(m).max()) for m in (signal[:, free], signal, transcription))
    if not all(v <= cap + 1.e-12 for v, cap in zip(limits, (.65, 1., 1.))):
        raise ArithmeticError('Activity contraction or input bound violated')

    def clock(field, default):
        if mode == 'homogeneous':
            return np.full(len(genes), default)
        values = np.array([field.get(g, default) for g in genes], dtype=np.float64)
        if np.any(values <= 0.) or not np.isfinite(values).all():
            raise ValueError('Positive finite turnover clocks and lengths required')
        return values

    delay = np.minimum(120., 2.+clock(evidence.spans, 16000.)/2000.)
    return Network(genes, nodes, clamps, signal, transcription, delay,
                   clock(evidence.rna_minutes, 240.), clock(evidence.protein_minutes, 1440.),
                   *limits)


def simulate(evidence, minutes, driver, mode='full'):
    """Return log2 RNA and protein deviations on the supplied 594 kinase clock.

    Pass the standard trace for the standard control and the tight trace otherwise.
    No input is extended beyond the supplied final time.
    """
    times = np.asarray(minutes, dtype=np.float64)
    driver = np.asarray(driver, dtype=np.float64)
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0. or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0.) or driver.ndim != 2 or driver.shape[1] != 3
            or len(driver) < 2 or driver[0, 0] != 0. or not np.isfinite(driver).all()
            or np.any(np.diff(driver[:, 0]) <= 0.) or driver[-1, 0] < times[-1]):
        raise ValueError('Require ordered clocks from zero with full kinase coverage')
    net = compile_network(evidence, mode)
    signals = .5*driver[:, 1:]
    if mode in ('no_erk', 'zero'):
        signals[:, 0] = 0.
    if mode in ('no_akt', 'zero'):
        signals[:, 1] = 0.
    process, mature, translate = 1./net.delay, np.log(2.)/net.rna_half, np.log(2.)/net.protein_half
    fastest = max(process.max(), mature.max(), translate.max(), .25)
    step = min(.5 if mode == 'half_step' else 1., 1./fastest)
    if not np.isfinite(fastest) or step <= np.spacing(times[-1]):
        raise ValueError('Clock cannot be resolved on this time grid')

    def boundary(t):
        return np.repeat([np.interp(t, driver[:, 0], v) for v in signals.T], 2)

    def derivative(state):
        active, slow, precursor, rna, protein = state
        tf = active if mode == 'nonadaptive' else active-slow
        return ((net.signal @ active - active)*.25, (active-slow)/45.,
                (net.transcription @ tf - precursor)*process,
                (precursor-rna)*mature, (rna-protein)*translate)

    state = [np.zeros(n) for n in (len(net.nodes), len(net.nodes), *([len(net.genes)]*3))]
    state[0][net.clamps] = boundary(0.)
    result = dict(genes=np.asarray(net.genes), minutes=times.copy())
    result['rna'] = np.zeros((len(times), len(net.genes)))
    result['protein'] = np.zeros_like(result['rna'])
    output = {t: i for i, t in enumerate(times)}
    t = 0.
    for stop in np.union1d(times, driver[driver[:, 0] <= times[-1], 0]):
        while t < stop:
            end = min(t+step, stop)
            dt = end-t
            # Heun is half the identity plus half two forward Euler steps.
            trial = [x+dt*v for x, v in zip(state, derivative(state), strict=True)]
            trial[0][net.clamps] = boundary(end)
            state = [.5*(x+y+dt*v) for x, y, v in zip(state, trial, derivative(trial), strict=True)]
            state[0][net.clamps] = trial[0][net.clamps]
            t = end
        if t in output:
            result['rna'][output[t]] = state[3]
            result['protein'][output[t]] = state[4]
    if not all(np.isfinite(result[key]).all() for key in ('rna', 'protein')):
        raise ArithmeticError('Nonfinite downstream state')
    return result
