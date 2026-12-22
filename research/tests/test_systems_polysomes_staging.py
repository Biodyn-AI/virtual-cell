"""Study 707. Synthetic byte fixtures only. No receiving data."""
import gzip

import numpy as np
import pytest

from scripts import systems_polysomes_staging as stage
from scripts import systems_polysomes_platform as assay


def fixture(monkeypatch, site):
    """Use a tiny deterministic array decoder. Keep the 702 roles and arithmetic."""
    roles = assay.assignments(site)
    genes = np.array(list("ABCDEFGH"))
    chromosome = np.array(list("1122334X"))
    both = np.array([True] * 7 + [False])
    roster = dict(genes=genes, chromosome=chromosome, common=both, trento=both, brown=both)
    roster[site.lower()] = np.ones(8, bool)
    design = dict(site=site, genes=genes, count=np.full(8, 2))
    raw = {}
    levels = np.random.default_rng(707).normal(size=(8, len(roles), 2, 2))
    for k, row in enumerate(roles):
        for j, condition in enumerate(("features", "withheld")):
            for a, arm in enumerate(("total", "poly")):
                raw[row[condition][arm]] = gzip.compress(levels[:, k, j, a].tobytes(), mtime=0)

    def decode(design, payload):
        z = np.frombuffer(payload, dtype=float)
        return dict(genes=genes, count=design["count"], level=z, above=(z > 0).astype(float))

    monkeypatch.setattr(assay, "measure", decode)
    return raw, design, roster, levels


def oracle(levels, train=None):
    """Naive per-arm per-array centering followed by leave-one-index-out means."""
    z = levels.copy()
    if train is not None:
        for i in np.ndindex(z.shape[1:]):
            z[(slice(None),) + i] -= np.median(levels[(train,) + i])
    change = np.zeros_like(z[:, :, 0])
    for k in range(z.shape[1]):
        for j in range(z.shape[1]):
            if j != k:
                change[:, k] += (z[:, j, 1] - z[:, j, 0]) / (z.shape[1] - 1)
    return dict(total=change[:, :, 0], poly=change[:, :, 1], y=change[:, :, 1]-change[:, :, 0])


@pytest.mark.parametrize("site", ["Brown", "Trento"])
def test_raw_roles_recover_arithmetic(monkeypatch, site):
    raw, design, roster, levels = fixture(monkeypatch, site)
    packet = stage.stage(site, raw, design, roster)
    np.testing.assert_equal(packet["levels"], levels)
    expected = oracle(levels)
    for name in expected:
        np.testing.assert_allclose(packet[name], expected[name], atol=1e-14)
    np.testing.assert_allclose(packet["features"][:, :, :2], levels[:, :, 0])
    full = levels[:, :, 1].mean(axis=1)-levels[:, :, 0].mean(axis=1)
    np.testing.assert_allclose(packet["y"].mean(axis=1), full[:, 1]-full[:, 0], atol=1e-14)
    for k, row in enumerate(assay.assignments(site)):
        ids = packet["ids"][k]
        assert list(ids[:, 0]) == [row["features"]["total"], row["withheld"]["total"]]
        assert list(ids[:, 1]) == [row["features"]["poly"], row["withheld"]["poly"]]
        changed = levels.copy()
        changed[:, k] += 1000
        for center in ("training", "platform"):
            mask = np.array([True, False]*4)
            before = stage.centered_change(levels, mask, center=center)
            after = stage.centered_change(changed, mask, center=center)
            np.testing.assert_equal(after["y"][:, k], before["y"][:, k])

    ref = {key: raw[key] for key in packet["ids"][:, 0].ravel()}
    exposed = {key: raw[key] for key in packet["ids"][:, 1].ravel()}
    controls = stage.baseline(site, ref, design, roster)
    assert "y" not in controls and "levels" not in controls
    restored = stage.finish(controls, exposed, design)
    assert packet.keys() == restored.keys()
    for name in packet:
        np.testing.assert_equal(packet[name], restored[name])
    with pytest.raises(ValueError):
        stage.baseline(site, raw, design, roster)


def test_disjoint_outer_and_fresh_inner_center(monkeypatch):
    raw, design, roster, levels = fixture(monkeypatch, "Trento")
    packet = stage.stage("Trento", raw, design, roster)
    mask = np.arange(8) != 4
    held = {"1", "4"}
    train, test = [2, 3, 5], [0, 1, 6]
    truth = oracle(levels, train)
    z = stage.fold(packet, "common", held, 2, allowed=mask)
    assert set(z) == {"train_idx", "test_idx", "x_train", "y_train", "x_test"}
    np.testing.assert_equal(z["train_idx"], train)
    np.testing.assert_equal(z["test_idx"], test)
    np.testing.assert_allclose(z["x_train"], packet["features"][train])
    np.testing.assert_allclose(z["x_test"], packet["features"][test, 1])
    np.testing.assert_allclose(z["y_train"], truth["y"][train], atol=1e-14)
    answers = stage.answers(packet, "common", held, allowed=mask)
    np.testing.assert_equal(answers["test_idx"], test)
    for arm in truth:
        np.testing.assert_allclose(answers[arm], truth[arm][test], atol=1e-14)
    subset = stage.calibration(packet, "common", held, allowed=mask)
    np.testing.assert_equal(subset["levels"], levels[train])
    np.testing.assert_equal(subset["train_idx"], train)
    inner = stage.centered_change(subset["levels"], np.array([True, True, False]))
    np.testing.assert_allclose(inner["y"], oracle(levels, [2, 3])["y"][train], atol=1e-14)
    assert not np.allclose(inner["y"], z["y_train"])
    assert not any(np.shares_memory(x, y) for x in [*z.values(), *subset.values()]
                   for y in packet.values())
    # No held or withheld response may be required to construct this training call.
    packet["levels"][[0, 1, 4, 6, 7]] = np.nan
    packet["features"][test, 2] = np.nan
    for name in ("total", "poly", "y"):
        packet[name][:] = np.nan
    after = stage.fold(packet, "common", held, 2, allowed=mask)
    for k in z:
        np.testing.assert_equal(z[k], after[k])


def test_shift_cancels_and_held_genes_cannot_leak_through_median():
    levels = np.random.default_rng(1).normal(size=(11, 4, 2, 2))
    train = np.arange(11) < 7
    shifted = levels.copy()
    shifted[~train, :, 1] += 500
    shifted -= np.median(shifted, axis=0)
    expected = oracle(levels, train)
    centered = stage.centered_change(shifted, train)
    for k in expected:
        np.testing.assert_allclose(centered[k][train], expected[k][train], atol=1e-13)
    with pytest.raises(ValueError):
        stage.centered_change(levels, np.zeros(11, bool))
    with pytest.raises(ValueError):
        stage.centered_change(levels, train, center="global")


def test_panel_guards_and_empty_source(monkeypatch):
    raw, design, roster, _ = fixture(monkeypatch, "Brown")
    packet = stage.stage("Brown", raw, design, roster)
    allowed = np.zeros(8, bool)
    with pytest.raises(ValueError):
        stage.fold(packet, "brown", "X", 1, allowed=allowed)
    z = stage.fold(packet, "brown", "X", 1, allowed=allowed, center="platform")
    assert z["x_train"].shape == (0, 3, 6) and z["y_train"].shape == (0, 3)
    np.testing.assert_equal(z["test_idx"], [7])
    for panel, held, k in [("trento", "1", 1), ("common", "X", 1), ("common", [], 1),
                           ("common", ["2", "Z"], 1), ("common", "2", 0), ("common", "2", 4)]:
        with pytest.raises(ValueError):
            stage.fold(packet, panel, held, k)
    with pytest.raises(ValueError):
        stage.fold(packet, "common", "1", 1, allowed=np.ones(8, int))


def test_roles_reject_bad_bytes_and_mixed_rosters(monkeypatch):
    raw, design, roster, _ = fixture(monkeypatch, "Brown")
    a, b = list(raw)[:2]
    repacked = gzip.compress(gzip.decompress(raw[b]), mtime=42)
    for values in (dict(raw, extra=b""), {k: v for k,v in raw.items() if k != b},
                   {**raw, a: raw[b]}, {**raw, a: repacked}, {**raw, a: b"bad"}):
        with pytest.raises(ValueError):
            stage.stage("Brown", values, design, roster)
    with pytest.raises(ValueError):
        stage.stage("Brown", raw, design, dict(roster, genes=roster["genes"][::-1]))
    with pytest.raises(ValueError):
        stage.stage("Brown", raw, design, dict(roster, brown=roster["trento"]))


def test_empty_prediction_can_be_called_without_any_exposure_bytes(monkeypatch):
    raw, design, roster, _ = fixture(monkeypatch, "Trento")
    ref = {k: raw[k] for k in stage.identifiers("Trento")[:, 0].ravel()}
    controls = stage.baseline("Trento", ref, design, roster)
    mask = np.zeros(8, bool)
    z = stage.fold(controls, "common", "1", 1, allowed=mask, center="platform")
    assert z["y_train"].shape == (0, 4)
    np.testing.assert_equal(z["x_test"], controls["features"][:2, 0])
    with pytest.raises(ValueError):
        stage.fold(controls, "common", "1", 1, center="platform")


def test_catalog_maps_no_monosome_or_other_arrays():
    rows = []
    for row in assay.assignments("Brown"):
        for key in ("features", "withheld"):
            for arm, gsm in row[key].items():
                rows.append(dict(replicate=row["index"], condition="reference" if key == "features" else "E2",
                                 gsm=gsm, arm=arm))
    urls = [f"ftp://ftp.ncbi.nlm.nih.gov/geo/samples/GSM462nnn/{r['gsm']}/suppl/{r['gsm']}.CEL.gz" for r in rows]
    urls.append("ftp://ftp.ncbi.nlm.nih.gov/geo/samples/GSM462nnn/GSM462100/suppl/GSM462100.CEL.gz")
    meta = dict(roster=rows, sample_protocols=dict(Sample_supplementary_file=urls,
                Sample_platform_id=["GPL6244"], Sample_channel_count=["1"]))
    entries = stage._records("Brown", meta)
    assert len(entries) == 12
    assert {e["url"] for e in entries} == {u.replace("ftp://", "https://") for u in urls[:-1]}
    rows[0]["condition"] = "E2"
    with pytest.raises(ValueError):
        stage._records("Brown", meta)
