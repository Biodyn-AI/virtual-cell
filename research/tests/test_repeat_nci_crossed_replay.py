import numpy as np

from repeat_nci_crossed_replay import resample_curve_losses


def test_unequal_cells_and_missing_crossings_match_an_explicit_resample():
    cells = np.array([3, 5, 3, 3, 5])
    drugs = np.array([9, 7, 7, 8, 8])
    dates = np.array([2, 1, 1, 2, 1])
    loss = np.arange(10.).reshape(5, 2)
    draws = 93
    expected = []
    rng = np.random.default_rng(591)
    mult = [rng.multinomial(len(np.unique(k)), np.full(len(np.unique(k)), 1/len(np.unique(k))), draws)
            for k in (cells, drugs, dates)]
    for cw, dw, tw in zip(*mult):
        copies = []
        for i, cell in enumerate(sorted(set(cells))):
            rows = []
            for j in np.flatnonzero(cells == cell):
                reps = dw[sorted(set(drugs)).index(drugs[j])] * tw[sorted(set(dates)).index(dates[j])]
                rows.extend([loss[j]] * reps)
            if rows:
                copies.extend([np.mean(rows, axis=0)] * cw[i])
        if copies:
            expected.append(np.mean(copies, axis=0))
    np.testing.assert_allclose(resample_curve_losses(loss, cells, drugs, dates, draws=draws, seed=591), expected)
