"""Integrate gross native chain births and compute a declared reference-chain cost."""
import numpy as np


def chain_cost(length):
    """Charging uses one ATP per residue; elongation uses two GTP per peptide bond."""
    if type(length) is not int or length < 1:
        raise ValueError("A chain length must be a positive integer")
    return {"ATP_to_AMP": length, "GTP_to_GDP": 2*(length - 1)}


def integrate_births(dense, species, constants, times, degree):
    """Integrate the native rates using the retained BDF trajectory on each step."""
    times = np.asarray(times, dtype=float)
    if times[0] != dense.ts[0] or times[-1] != dense.ts[-1] or not np.all(np.diff(times) > 0):
        raise ValueError("Birth times must span the full solution in increasing order")
    # Cut the quadrature at both solver steps and every reporting boundary.
    edges = np.union1d(dense.ts, times)
    mid = (edges[:-1] + edges[1:]) / 2
    half = np.diff(edges) / 2
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    accumulated = {gene: np.empty(len(mid)) for gene in constants}
    for start in range(0, len(mid), 64):
        section = slice(start, start + 64)
        nodes_s = mid[section, None] + half[section, None]*nodes
        states = dense(nodes_s.ravel())
        eif4e = states[species.index('EIF4E')]
        if not np.all(np.isfinite(eif4e)) or np.min(eif4e) < 0:
            raise ValueError("Invalid EIF4E concentration in translation quadrature")
        for gene, law in constants.items():
            rna = states[species.index(law["mRNA"])]
            if not np.all(np.isfinite(rna)) or np.min(rna) < 0:
                raise ValueError(f"Invalid {gene} RNA concentration in translation quadrature")
            # The reaction supplies the CYTOPLASMIC volume once, including for
            # nuclear protein products. The native extent scale is nmol.
            rates = law["kappa"] * rna * (eif4e/(law["Km"] + eif4e)) * law["source_volume_L"] * 1e-9
            accumulated[gene][section] = half[section] * (rates.reshape(nodes_s.shape) @ weights)
    checkpoints = np.searchsorted(edges, times)
    return {gene: np.r_[0., np.cumsum(values)][checkpoints] for gene, values in accumulated.items()}


def mixture_contrast_bounds(stimulated, vehicle, lengths):
    """Sharp EGF-minus-vehicle bounds over arm-specific mixtures of listed lengths."""
    lower, upper = chain_cost(min(lengths)), chain_cost(max(lengths))
    stimulated, vehicle = np.asarray(stimulated), np.asarray(vehicle)
    return {currency+'_mol': {'lower': (stimulated*lower[currency] - vehicle*upper[currency]).tolist(),
                              'upper': (stimulated*upper[currency] - vehicle*lower[currency]).tolist()}
            for currency in lower}
