"""Study 715. Generated observations and isolated-path checks only."""
import numpy as np
import pytest

from scripts import systems_protein_transfer_controls as model


def fixtures(n=280):
    rng = np.random.default_rng(375)
    genes = np.array([f"fake-{i:04d}" for i in range(n)])
    names = np.array([*model.COMPACT, *(f"extra{i}" for i in range(209-len(model.COMPACT)))])
    bio = rng.normal(size=(n, 6))

    def packet(train=0):
        rna = rng.normal(size=n)
        rna[::13] = np.nan
        valid = np.isfinite(rna)
        bank = rng.normal(size=(209,n))*.04 + .1*rna
        bank[:, ~valid] = 0.
        row = dict(genes=genes, chromosome=np.array([str(i%3) for i in range(n)]),
                   minutes=np.array([1440]), names=names, valid=valid, rna=rna, predictions=bank)
        if train:
            mask = valid & (np.arange(n)%5 != train)
            y = .2*rna + .04*bio[:, 0] + .1*rng.normal(size=n)
            y[~mask] = np.nan
            reps = y[:, None] if train == 1 else y[:, None] + np.array([[-.05, 0., .05]])
            row.update(y=y, mask=mask, replicates=reps)
        return row

    return packet(), {"Boston":packet(3), "EMBL":packet(1)}, bio


def test_robust_linear_and_unpenalized_location():
    x = np.arange(12.)[:, None]
    y = .2*x[:, 0] - .8
    w = np.arange(1.,13.)
    w /= w.mean()
    average = np.average(x[:, 0], weights=w)
    z = (x[:, 0]-average)/np.sqrt(np.average((x[:, 0]-average)**2, weights=w))
    loading = (z*w @ y)/(w @ (z*z)+2.)
    np.testing.assert_allclose(model.ridge(x, y, w, x, 2.), loading*z + np.average(y, weights=w))
    y[0] += 200.
    a = model.ridge(x, y, w, x, .01, robust=True)
    b = model.ridge(x, y, w, x, .01)
    assert np.abs(a-y)[1:].mean() < .05 < np.abs(b-y)[1:].mean()
    same = np.zeros_like(y)+.35
    np.testing.assert_allclose(model.ridge(x, same, w, x, 8., robust=True), same)


def test_convex_global_certificate_and_boundary():
    x = np.array([[0., 1.], [1., -1.], [-1., 0.]])
    target = np.array([.1, .6, -.8])
    w = np.array([.1, 1., 1.9])
    grid = np.linspace(0, 1, 10001)[:, None]
    pairs = np.column_stack((grid, 1-grid))
    values = np.average((pairs@x.T-target)**2, axis=1, weights=w)+.0005*(pairs**2).sum(axis=1)
    answer, bound = model.simplex(x, target, w)
    loss = np.average((x@answer-target)**2, weights=w)+.0005*(answer**2).sum()
    assert abs(values.min()-loss) < 1e-8 and bound <= 1e-8
    assert min(answer) >= 0 and abs(answer.sum()-1.) <= 1e-12
    np.testing.assert_allclose(model.simplex(x, 10*x[:, 0], w)[0], [1., 0.], atol=1e-7)
    np.testing.assert_allclose(model.simplex(np.zeros((3, 5)), target, w)[0], np.ones(5)/5)


def test_annotations_are_finite_and_record_absence():
    g = np.array(["A", "B", "C", "D"])
    matrix = np.arange(64.).reshape(4,16)
    matrix[0] = np.nan
    matrix[1, 10] = np.nan
    arch = dict(genes=g, names=np.array(model.ARCH), features=matrix)
    clocks = dict(genes=g, protein_half_min=np.array([1440., 2880., np.nan, 720.]),
                  native_min=np.array([np.nan, 2880., np.nan, 720.]))
    auxiliary = dict(loading=np.full(4, 2.), lengths=np.full(4, 100.), known_length=np.ones(4, bool))
    x = model.annotations(g, arch, clocks, auxiliary)
    assert x.shape == (4,38) and np.isfinite(x).all()
    np.testing.assert_allclose(x[:,32], [0.,1.,0.,-1.])
    np.testing.assert_equal(x[0,16:32], 1.)
    assert x[1,26] == 1 and x[1,14] == np.log2(1+matrix[1,14])
    assert x[0,0] == np.log2(matrix[2,0]+1)
    with pytest.raises(ValueError):
        model.annotations(g[::-1], arch, clocks, auxiliary)


def test_donor_weights_and_pair_isolation():
    target, refs, bio = fixtures()
    x = model.features(target, bio)
    left, right = [model.features(r, bio) for r in refs.values()]
    weight = model.balance([np.array([.3, .7, .1]), np.ones(5)])
    np.testing.assert_allclose([weight[:3].sum(), weight[3:].sum(), weight.mean()], [4.,4.,1.])
    mean, adjusted = model.gene_predictions(x, [left, right])
    for i in np.flatnonzero(target["valid"]):
        active = [r for r in (left,right) if r["mask"][i]]
        labels = [r["y"][i] for r in active]
        assert mean[i] == pytest.approx(np.mean(np.clip(labels,-1.,1.)) if labels else 0.)
        num, den = 0., 1.
        for r in active:
            c, z = (r["rna"][i]-x["rna"][i])[1:3]
            k = np.exp(-.5*((c/.5)**2+(z/1.5)**2))
            num += k*np.clip(r["y"][i]-r["base"][i],-1,1)
            den += k
        assert adjusted[i] == pytest.approx(x["base"][i]+num/den)
    matched = model.pair_features(left, right)
    mutated = dict(left, y=left["y"]+100.)
    np.testing.assert_equal(model.pair_features(mutated, right), matched)
    assert not np.any(matched[~right["mask"],-8:])
    none = dict(right, mask=np.zeros_like(right["mask"]))
    np.testing.assert_equal(model.gene_predictions(x, [none, none])[1], x["base"])


def test_no_recipient_outcomes_or_misassignment():
    target, refs, bio = fixtures()
    for key in ("mask", "y", "replicates", "extra"):
        with pytest.raises(ValueError):
            model.forecasts({**target, key: 0}, refs, bio)
    with pytest.raises(ValueError):
        model.forecasts(target, {"Boston":refs["Boston"]}, bio)
    with pytest.raises(ValueError):
        model.forecasts(target, {**refs, "EMBL":dict(refs["EMBL"], genes=target["genes"][::-1])}, bio)


def test_estimation_is_reproducible_and_padded(monkeypatch):
    x, train, bio = fixtures()
    # Only reduce tree sizes. Keep all other fitting, scaling and routing code.
    monkeypatch.setattr(model, "ITERATIONS", 3)
    monkeypatch.setattr(model, "TREES", 4)
    first, info = model.forecasts(x, train, bio)
    second, _ = model.forecasts(x, dict(reversed(list(train.items()))), bio)
    assert len(model.NAMES) == len(set(model.NAMES)) == 22
    assert first.shape == (22, len(bio)) and np.isfinite(first).all()
    assert info["gap"] <= 1e-8 and not first[:, ~x["valid"]].any()
    assert all(n.startswith("ctl_") for n in model.NAMES)
    np.testing.assert_equal(first, second)
    baseline = np.mean([np.median(t["y"][t["mask"]]) for t in train.values()])
    np.testing.assert_allclose(first[0,x["valid"]], baseline)


def test_external_audit_is_fold_specific(tmp_path):
    study = tmp_path/"study"
    allowed = study/"folds"/"EMBL"/"Boston.npz"
    opened = set()
    hook = model.guard(study, {allowed}, opened)
    hook("open", (str(allowed), "r"))
    assert opened == {allowed}
    for path in [study/"score_only"/"EMBL.npz", study/"folds"/"Turku"/"EMBL.npz", tmp_path/"other.npz"]:
        with pytest.raises(PermissionError):
            hook("open", (str(path), "r"))
    with pytest.raises(PermissionError):
        hook("socket.connect", ())
