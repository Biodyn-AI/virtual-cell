"""Synthetic tests only. No assay archive is required."""
import numpy as np
import pytest

from scripts import systems_site_readout as readout


def synthetic():
    graph = dict(genes=np.array(["A", "B", "C"]), nodes=np.array(["C", "A"]),
                 substrate_gene=np.array([2, 0, 0, 2]))
    total = np.array([[0., 0., 0.], [1., 3., 1.], [2., 4., 6.]])
    site = np.array([[0.] * 4, [1., 2., 3., 4.], [4., 6., 8., 2.]])
    f = dict(minutes=np.array([0, 5, 15]), genes=graph["genes"], nodes=graph["nodes"],
             site=site, protein=total, site_abundance=site + total[:, [2, 0, 0, 2]])
    return graph, f


def test_clocks_dual_epitope_and_only_one_total():
    graph, f = synthetic()
    times = np.array([0, 15])
    assay = dict(site1=np.array([1, 3]), site2=np.array([2, -1]), minutes=times[1:])
    bank, error = readout.components(graph, f, f["minutes"], times, np.ones((2, 4)))
    assert error == 0
    np.testing.assert_array_equal(bank[:, 1, 1], [8, 6, 2, 3])
    projected = readout.project(assay, times, bank)
    np.testing.assert_array_equal(projected[:, :, 0], [[9, 8], [7, 2], [2, 6], [3, 7]])


@pytest.mark.parametrize("defect", ["addition", "gene", "clock", "duplicate", "infinite", "rest"])
def test_changed_axes_or_values_fail_closed(defect):
    graph, f = synthetic()
    times = np.array([0, 15])
    if defect == "addition":
        f["site_abundance"][1, 1] += .1  # an intermediate clock absent in the final assay
    if defect == "gene":
        f["genes"] = f["genes"][::-1]
    if defect == "clock":
        times[1] = 14
    if defect == "duplicate":
        f["minutes"][1] = 0
    if defect == "infinite":
        f["protein"][2, 1] = np.inf
    if defect == "rest":
        f["site"][0, 2] = f["site_abundance"][0, 2] = 1.
    with pytest.raises(ValueError):
        readout.components(graph, f, f["minutes"], times, np.zeros((2, 4)))


def test_full_field_keeps_reconstructions_and_prior_controls():
    labels = ["zero", "twice", "model", "alias", "other"]
    bank = np.stack([np.array([[0., v, v]]) for v in (0., 2., 1., 1., 3.)])
    bank[-1, 0, 2] = 1.  # a partial match is not a copy
    names, spec, parts, audit = readout.contest(labels, bank, "model", 2)
    assert names[:5] == ["model", "zero", "twice", "alias", "other"]
    assert len(spec) == 35 and len(parts["field"]) == 22 and len(parts["own_pairs"]) == 12
    assert len(parts["earlier"]) == 5
    assert audit["aliases"] == ["alias"]
    assert audit["reconstructions"] == ["50%:zero+twice"]
    assert names.index("50%:zero+twice") in parts["field"]
    assert names.index("50%:zero+twice") not in parts["distinct"]
    assert names.index("other") in parts["distinct"]
    assert not any("alias" in names[j] for j in parts["distinct"])
    assert spec[names.index("25%:zero+twice")] == (1, 2, .25)


def test_paired_field_reselects_and_certifies_gains():
    labels = ["zero", "twice", "model", "other"]
    p = np.array([[[0.], [0.]], [[2.], [2.]], [[1.], [1.]], [[3.], [0.]]])
    names, spec, parts, _ = readout.contest(labels, p, "model", 2)
    y = np.array([[0.], [2.]])
    p = p[[labels.index(k) for k in names[:4]]]
    point = readout.point_fields(y, p, np.array(["B", "A"]), spec, parts, False)
    assert point["field"]["gain"] == 0.
    assert point["field"]["winner"] == 1
    assert point["field"]["rivals"] == 12
    assert point["own_pairs"]["rivals"] == 9
    # In each deletion one of the opposing constant alternatives has no error.
    sums, size, _ = readout.metrics(y, p, np.array(["B", "A"]), spec, False)
    rows = readout.prior.infer(sums, size, names, parts, 2048)
    assert rows["field"]["omissions"] == [-1., -1.]
    assert rows["field"]["lower_97_5"] == -1.
    assert rows["field"]["upper_97_5"] == 0.
    assert rows["field"]["lower_pct_97_5"] is None


def test_finer_step_substitutes_whole_block():
    labels = ["a", "b"] + ["coupled." + k for k in readout.CHANNELS] + ["control"]
    bank = np.arange(14, dtype=float).reshape(7, 1, 2)
    finer = np.zeros((4, 1, 2))
    fine = readout.refine(labels, bank, finer)
    assert not fine[2:6].any() and bank[2:6].all()
    np.testing.assert_array_equal(fine[[0, 1, 6]], bank[[0, 1, 6]])
