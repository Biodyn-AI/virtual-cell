from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_score import draw_scores, pair_weights


def test_repeated_wells_do_not_make_a_pair_more_important_and_equal_predictions_tie():
    pairs = np.array(["u/v", "u/v", "w/x"])
    w = pair_weights(pairs)
    np.testing.assert_allclose(w / w.sum(), [0.25, 0.25, 0.5])
    loss = np.array([[0, 0, 9], [1, 1, 10], [3, 3, 12]], float)
    draws = draw_scores(
        loss, pairs, [np.array(["f", "f", "g"]), np.array(["p", "q", "q"])], 350
    )
    np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
    np.testing.assert_allclose(draws[:, 2] - draws[:, 0], 9, atol=2e-6)


def test_direct_comparison_cli_preserves_registered_scores(tmp_path, monkeypatch):
    import json
    import repeat_matrix_score as matrix

    (tmp_path / "scores.json").write_text("primary result")
    keys = []

    def fake_score(root, site, draws, nominee):
        keys.append((site, draws, nominee))
        return {
            "rank": 1,
            "mae": 2.0,
            "nearest": "other",
            "gain": 0.1,
            "prospective_lower": None,
            "nominated": nominee,
        }

    monkeypatch.setattr(matrix, "score", fake_score)
    matrix.main(["score", str(tmp_path), "--draws", "17", "--compare", "direct_median"])
    assert (tmp_path / "scores.json").read_text() == "primary result"
    assert len(keys) == 4 and all(
        k[1:] == (17, "foundation/tabicl_original_direct_median") for k in keys
    )
    assert set(json.loads((tmp_path / "all_rivals_direct.json").read_text())) == set(
        matrix.SITES
    )
