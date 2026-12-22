"""Project the two authorized off-center rosters after the joint forecast freeze."""
from pathlib import Path

import numpy as np
import pandas as pd


def project(source: Path, ids: dict, masked: np.ndarray) -> dict:
    """The caller verifies the signed bank, roster identity and source digest first."""
    sites = ('FF', 'FG')
    if set(ids) != set(sites) or masked.ndim != 1:
        raise ValueError('Expected two complete site rosters and a global mask')
    code = np.zeros(len(masked), dtype=np.uint8)
    for i, site in enumerate(sites, 1):
        wells = ids[site]
        if (wells.ndim != 2 or not len(wells) or wells.shape[1] != 8
                or wells.dtype.kind not in 'ui' or wells.min() < 0 or wells.max() >= len(masked)
                or not np.isnan(masked[wells]).all()):
            raise ValueError(f'Invalid or previously measured neighbors at {site}')
        code[wells] = i
    keep = code > 0
    if keep.sum() != sum(index.size for index in ids.values()):
        raise ValueError('Repeated physical well')
    # The first line is the header. Skip other rows before numeric parsing.
    rows = pd.read_csv(
        source, usecols=['SCREENER', 'VALID', 'NSC2', 'PERCENTGROWTH'],
        skiprows=lambda line: line > 0 and (line > len(code) or not code[line-1]),
        dtype={'PERCENTGROWTH': np.float64}, float_precision='round_trip',
    )
    if (len(rows) != keep.sum() or not rows.VALID.eq('Y').all() or rows.NSC2.isna().any()
            or not np.array_equal(rows.SCREENER, np.array(sites)[code[keep]-1])
            or not np.isfinite(rows.PERCENTGROWTH).all()):
        raise ValueError('Missing or inconsistent off-center measurements')
    values = np.full(len(code), np.nan)
    values[keep] = rows.PERCENTGROWTH.to_numpy()
    return {site: values[index] for site, index in ids.items()}
