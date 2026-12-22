import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_organoid_adherent_independent import donor_scores


def test_pairwise_differences_equal_explicit_donor_duplication_with_missing_gene_and_singleton():
    y = np.array([[1.0, 2.0, np.nan], [3.0, 5.0, 4.0], [1.0, 0.0, 4.0], [30, 40, 9.0]])
    p = np.array([[5.0, 1.0, 0.0], [8.0, 2.0, 4.0], [2.0, 1.0, 6.0], [6.0, 5.0, 4.0]])
    tissues = np.array(["a", "a", "a", "b"])
    weight = np.array([[1, 1, 1, 1], [2, 1, 0, 1]], dtype=float)
    calc = donor_scores(y, p, tissues, weight)
    for i, w in enumerate(weight.astype(int)):
        ind = np.repeat(np.arange(4), w)
        mom = np.zeros(3)
        for group in np.unique(tissues):
            for gene in range(y.shape[1]):
                ix = ind[(tissues[ind] == group) & np.isfinite(y[ind, gene])]
                if len(ix) < 2:
                    continue
                a = y[ix, gene]
                b = p[ix, gene]
                a = a - a.mean()
                b = b - b.mean()
                mom += np.array([a @ b, a @ a, b @ b])
        assert np.isclose(calc["within_tissue"][i], mom[0] / np.sqrt(mom[1] * mom[2]))
        assert np.isclose(calc["mae"][i], np.nanmean(abs(y - p), axis=1)[ind].mean())
    assert np.all(
        donor_scores(y, np.zeros_like(p), tissues, weight)["specificity"] == 0
    )
