"""A signed, relative-state extension driven by the native MCF10A kinase solution."""
import numpy as np
from scipy.sparse import csr_matrix

from .systems_regulation import Evidence

INPUTS = ('MAPK1','MAPK3','AKT1','AKT2')
MODES = ('full','unlimited','no_feedback','instant','homogeneous','no_erk','no_akt',
         'zero','shuffle_targets','shuffle_signals','standard','tail')
CLOCKS = (0,5,10,15,20,30,40,60,90,120,180,240,300,480,1440,2880)


def kinase_input(early, late):
    """Use only the native drug-free vehicle predictions and matched mock trajectories."""
    if early['sbml_sha256'] != late['sbml_sha256']:
        raise ValueError('Different signaling models')
    arms = early['arms']['vehicle']
    extended = late['cohorts']['18']
    by_dose = extended['by_EGF_ng_ml']
    rows = []
    for times, names, on, off in (
        (early['minutes'], ('ppERK_nmol','ppAKT_nmol'), arms['EGF'], arms['mock']),
        (extended['minutes'], ('ppERK','S473_known'), by_dose['10'], by_dose['0'])
    ):
        for i, t in enumerate(times):
            if rows and t <= rows[-1][0]:
                continue
            if any(min(on[k][i], off[k][i]) <= 0 for k in names):
                raise ValueError('Nonpositive kinase pool')
            rows.append([t, *[np.log2(on[k][i]/off[k][i]) for k in names]])
    return np.array(rows)


def _matrix(edges, targets, sources):
    """Keep ordered signed edges, normalized by each recipient's weight norm."""
    rows = {name:i for i,name in enumerate(targets)}
    cols = {name:i for i,name in enumerate(sources)}
    matrix = csr_matrix((list(edges.values()), ([rows[b] for a,b in edges],
                                                 [cols[a] for a,b in edges])),
                        shape=(len(rows), len(cols)), dtype=float)
    norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    matrix.data /= np.repeat(norm, np.diff(matrix.indptr))
    return matrix


class Circuit:
    """Immutable topology and kinetic arrays shared by simulation variants."""
    def __init__(self, evidence: Evidence):
        self.genes = tuple(sorted({b for a,b in evidence.transcription}))
        self.nodes = tuple(sorted(set(INPUTS) | {g for pair in evidence.signaling for g in pair}
                                  | {a for a,b in evidence.transcription}))
        self.regulation = _matrix(evidence.transcription, self.genes, self.nodes)
        self.signals = _matrix(evidence.signaling, self.nodes, self.nodes)
        index = {name:i for i,name in enumerate(self.nodes)}
        self.clamps = [index[k] for k in INPUTS]
        linked = [(i, index[g]) for i,g in enumerate(self.genes) if g in index and g not in INPUTS]
        self.feedback = np.array([a for a,b in linked], dtype=int)
        self.recipients = np.array([b for a,b in linked], dtype=int)
        def aligned(field, default):
            return np.array([field.get(g, default) for g in self.genes], dtype=float)
        self.delay = (2.+aligned(evidence.spans, 16000)/2000.).clip(max=120.)
        self.rna_half = aligned(evidence.rna_minutes, 240.)
        self.protein_half = aligned(evidence.protein_minutes, 1440.)
        mass = aligned(evidence.demand, 0.)
        if (min(self.rna_half.min(),self.protein_half.min(),self.delay.min()) <= 0
                or mass.min() < 0 or not mass.sum() > 0):
            raise ValueError('Missing turnover or translation panel')
        self.mass = mass/mass.sum()


def simulate(net, minutes, driver, mode='full', max_step=1.):
    """Exponential midpoint integration with explicit forcing knots and shared supply."""
    times = np.asarray(minutes, dtype=float)
    driver = np.asarray(driver, dtype=float)
    if (mode not in MODES or times.ndim != 1 or len(times) < 2 or times[0] != 0
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or driver.ndim != 2 or driver.shape[1] != 3 or len(driver) < 2
            or np.any(np.diff(driver[:,0]) <= 0) or not np.isfinite(driver).all()
            or driver[0,0] != 0 or times[-1] > driver[-1,0] or not 0 < max_step <= 1):
        raise ValueError('Invalid variant, driver, step or output times')
    signal, transcription = net.signals, net.regulation
    rng = np.random.default_rng(594)
    if mode == 'shuffle_targets':
        transcription = transcription[rng.permutation(len(net.genes))]
    if mode == 'shuffle_signals':
        signal = signal[rng.permutation(len(net.nodes))]
    uniform = mode == 'homogeneous'
    relax = (1./4., .1 if uniform else 1./net.delay,
             np.log(2)/(240. if uniform else net.rna_half),
             np.log(2)/(1440. if uniform else net.protein_half))
    drive = driver[:, 1:].copy()
    if mode in ('no_erk','zero'):
        drive[:, 0] = 0.
    if mode in ('no_akt','zero'):
        drive[:, 1] = 0.

    def boundary(t):
        values = [np.interp(min(t,300.) if mode=='tail' else t, driver[:,0], v) for v in drive.T]
        if mode == 'tail' and t > 300:
            values = np.asarray(values)*np.exp2(-(t-300)/120.)
        return np.repeat(np.tanh(.5*np.asarray(values)),2)

    def targets(states):
        active, precursor, rna, protein = states
        change = .8*(signal @ active)
        if mode != 'no_feedback':
            change[net.recipients] += .5*np.log2(protein[net.feedback])
        initiation = np.exp2(2*np.tanh(transcription @ active))
        factor = 1. if mode == 'unlimited' else 1./max(1., float(net.mass @ rna))
        return (np.tanh(change), initiation, initiation if mode=='instant' else precursor, factor*rna)

    rates = {}
    def advance(initial, at, dt, end):
        if dt not in rates:
            rates[dt] = [-np.expm1(-dt*k) for k in relax]
        updated = [x+step*(equilibrium-x) for x,step,equilibrium in
                   zip(initial,rates[dt],targets(at),strict=True)]
        updated[0][net.clamps] = boundary(end)
        if mode == 'instant':
            updated[1] = np.exp2(2*np.tanh(transcription @ updated[0]))
        return updated

    output = {k:[] for k in ('activity','precursor','rna','protein','allocation')}
    states = [np.zeros(len(net.nodes)), *[np.ones(len(net.genes)) for _ in range(3)]]
    states[0][net.clamps] = boundary(0.)
    t = 0.
    for stop in np.union1d(times, driver[driver[:,0] <= times[-1], 0]):
        while t < stop:
            end = min(t+max_step, stop)
            mid = advance(states, states, .5*(end-t), .5*(t+end))
            states = advance(states, mid, end-t, end)
            t = end
        if t in times:
            output['activity'].append(states[0])
            for k, stock in zip(('precursor','rna','protein'), states[1:], strict=True):
                output[k].append(np.log2(stock))
            output['allocation'].append(1. if mode == 'unlimited' else 1./max(1.,float(net.mass @ states[2])))
    predictions = {k:np.stack(v) for k,v in output.items()}
    if not all(np.isfinite(v).all() for v in predictions.values()):
        raise ArithmeticError('Nonfinite relative cell state')
    return predictions
