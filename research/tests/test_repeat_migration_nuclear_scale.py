from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_migration_nuclear_scale import normalize, later_windows, checked_geometry


def test_units_and_equivariance():
    x = np.arange(140, dtype=float).reshape(2, 7, 10) + 2
    original = x.copy()
    scaled, factor = normalize(x, 120)
    magnified = x.copy()
    magnified[:, :, [0, 1, 2, 3, 8, 9]] *= 3
    magnified[:, :, [4, 5]] *= 9
    other, new_factor = normalize(magnified, 120)
    np.testing.assert_allclose(scaled, other)
    np.testing.assert_allclose(new_factor, factor / 3)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(scaled[:, :, 6:8], x[:, :, 6:8])
    np.testing.assert_allclose(np.median(scaled[:, :, 5], axis=1), 120)


def test_seven_complete_future_input_frames():
    assert list(later_windows({*range(1, 34)} - {12}, 7))[0] == 19
    assert list(later_windows(set(range(1, 25)), 7))[0] == 17
    assert not list(later_windows(set(range(1, 17)), 7))
    assert np.isnan(checked_geometry(b"1\tNA\t2", 3)[1])


def test_endpoint_extraction_requires_three_observed_steps(tmp_path):
    import gzip
    from repeat_migration_scale_score import targets

    fields = "Lab Person Experiment Technical_replicate Condition Folder Cell_id Timepoint".split()
    filename = tmp_path / "geometry.tsv.gz"
    with gzip.open(filename, "wt") as stream:
        stream.write("\t".join(fields + [f"geometry{i}" for i in range(10)]) + "\n")
        for t in (7, 8, 9, 10, 17, 18, 20):
            row = [
                2,
                1,
                1,
                "C1",
                "C",
                "folder",
                17,
                t,
                t,
                3 * t,
                2 * t,
                -t,
                1,
                1,
                1,
                1,
                1,
                1,
            ]
            stream.write("\t".join(map(str, row)) + "\n")
    ids = np.asarray([[2, 1, 1, 1, 0, 17, 7], [2, 1, 1, 1, 0, 17, 17]])
    displacements = targets(filename, ids)
    np.testing.assert_array_equal(displacements[0], [3, 9, 6, -3])
    assert np.isnan(displacements[1]).all()


def test_stacking_uses_native_displacements_after_normalized_training(monkeypatch):
    import io
    import json
    import repeat_migration_study as study

    factors = np.array([0.5, 1.0, 3.0, 2.0])
    native = np.array([[1.0, -2.0], [3.0, 1.0], [2.0, 2.0], [-1.0, 4.0]])
    normalized = native * factors[:, None]
    ids = np.array([[1, i // 2 + 1, 1, 1, 0, i, 7] for i in range(4)])
    stream = io.BytesIO()
    np.savez(
        stream,
        x1=normalized,
        y1=normalized,
        ids1=ids,
        x2=normalized[:1],
        ids2=ids[:1],
        x3=normalized[1:2],
        ids3=ids[1:2],
    )
    stream.seek(0)

    def estimates(x, y, w, condition, xt, ct):
        np.testing.assert_array_equal(x, y)
        return {
            key: xt.copy() for key in ("simple", "coupled_all_30", "coupled_motion_30")
        }

    def stack(options, target, weights):
        np.testing.assert_array_equal(target, native)
        for out in options.values():
            np.testing.assert_array_equal(out, native)
        return {key: float(i == 0) for i, key in enumerate(options)}

    monkeypatch.setattr(study, "methods", estimates)
    monkeypatch.setattr(study, "mixture", stack)
    bank = study.fit_payload(stream, target_scale=factors)
    assert json.loads(bank["parameters"].tobytes())["coupling_development_error"] == 0
