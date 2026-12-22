"""Use the paired sample to distribute the last probability bin in original counts."""
import numpy as np

from scripts.repeat_external_replay import verify
from scripts.repeat_surface_score import GRID, envelope


def medians(cdf, references):
    """Split the open top bin at the empirical counts without changing any issued CDF value."""
    if (cdf.ndim != 4 or cdf.shape[-1] != len(GRID)-1 or references.ndim != 2 or not len(references)
            or references.shape[1] != cdf.shape[2] or references.dtype.kind not in 'ui'
            or references.min() < 0 or not (cdf.min() >= 0 and cdf.max() <= 1)):
        raise ValueError('Require aligned CDFs and reference counts')
    base = GRID[np.count_nonzero(cdf < .5, axis=-1)]
    adapted = base.copy()
    for j in range(references.shape[1]):
        tail = np.sort(references[references[:, j] > GRID[-2], j].astype(np.int64))
        if not len(tail):
            continue
        top = base[..., j] == GRID[-1]
        below = cdf[..., j, -1][top].astype(float)
        # Find the first j with F + (1-F) j / n >= 1/2, using the lower median at ties.
        index = np.ceil(len(tail) * (.5-below) / (1.-below)).astype(int) - 1
        if np.any(index < 0) or np.any(index >= len(tail)):
            raise ValueError('Inconsistent upper tail')
        adapted[..., j][top] = tail[index]
    return base, adapted


def decompose(base, y):
    """Recover the part of absolute error common to every prediction at most 2048."""
    if base.max() > GRID[-1] or base.min() < 0 or y.shape != base.shape[1:]:
        raise ValueError('Expected aligned medians on the original grid')
    truth = y.astype(float)
    raw = np.abs(base-truth).mean(1)
    excess = np.maximum(0., truth-GRID[-1]).mean(0)
    np.testing.assert_allclose(raw, np.abs(base-np.minimum(truth, GRID[-1])).mean(1)+excess,
                               rtol=0., atol=1e-10)
    return raw, excess


def compare(raw, calibrated, names, protocol):
    """Compare corrected medians with all originals, the corrected field and their own baseline."""
    expanded = ['tail_' + k for k in names]
    if (raw.shape != calibrated.shape or raw.shape[1] != len(names) or len(names) < 2
            or len(set(names + expanded)) != 2*len(names) or names[-1] != 'matched'):
        raise ValueError('Different rival methods or nominee')

    def test(losses, keys):
        stats = envelope(losses, keys, len(keys)-1, seed=protocol, detailed=True,
                         alpha=.05/(protocol*(protocol+1)), two_sites=True)
        verify(losses, keys, stats, 65536, protocol, detailed=True)
        return stats

    return dict(all=test(np.column_stack((raw, calibrated)), names+expanded),
                extended=test(calibrated, expanded),
                own=test(np.c_[raw[:, -1], calibrated[:, -1]], [names[-1], expanded[-1]]))
