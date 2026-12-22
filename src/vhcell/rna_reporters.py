"""Expose native mRNA coordinates and baseline-relative folds without pseudocounts."""
import numpy as np


def select_rna(species, requested):
    available = {name[2:]:i for i,name in enumerate(species) if name.startswith('m_')}
    if requested == 'all':
        return available
    names = [name.strip() for name in requested.split(',')]
    if len(names) != len(set(names)) or any(n not in available for n in names):
        raise ValueError('Use unique native gene symbols or all for RNA reporters')
    return {name:available[name] for name in names}


def rna_trace(states, coordinates, *, absolute_tolerance=0.):
    """Rows are source concentration coordinates, columns are ordered sample times."""
    if not np.isfinite(absolute_tolerance) or absolute_tolerance < 0:
        raise ValueError('Invalid absolute RNA tolerance')
    output = {}
    for gene, index in coordinates.items():
        values = np.asarray(states[index],dtype=float)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError(f'Invalid RNA state for {gene}')
        # A baseline within solver resolution has no reliable fold. Keep raw signed excursions
        # within the integration tolerance, so numerical noise stays visible.
        minimum = float(np.min(values))
        if minimum < -absolute_tolerance or (values[0] > absolute_tolerance and minimum < 0):
            raise ValueError(f'RNA below admissible numerical range for {gene}: {minimum:g} nM')
        output[gene] = dict(nM=values.tolist(),
                            own_initial_fold=(values/values[0]).tolist() if values[0] > absolute_tolerance else None)
        if minimum < 0:
            output[gene]['negative_roundoff_nM'] = minimum
    return output
