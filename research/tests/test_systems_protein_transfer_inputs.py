"""Study 712. Strictly synthetic fold, omission and replay tests."""
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import systems_protein_transfer_inputs as transfer


def dummy(j=0):
    rna = np.array([-.4, np.nan, 0., 1., -2.])
    estimates = np.vstack((np.nan_to_num(rna)*.2 + j*np.isfinite(rna), np.zeros(5), np.nan_to_num(rna)))
    return dict(genes=np.array(list("ABCDE")), minutes=np.array([1440]), chromosome=np.array(list("1123X")),
                names=np.array(["assembly", "zero", "raw_1000"]), rna=rna, valid=np.isfinite(rna),
                predictions=estimates)


def panels(site, j=0):
    values = np.array([[.4, .2, .5], [1., 2., 3.], [1., 0., -1.], [3., 2., 3.], [.4, .5, -.5]]) + j
    mask = np.array([True, False, True, False, True])
    bank = {"primary": (values.mean(1), mask)}
    if site != "EMBL":
        for i in range(3):
            bank[f"omit{i+1}"] = (np.delete(values, i, 1).mean(1), mask.copy())
    return values, bank


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(transfer, "N", 5)
    monkeypatch.setattr(transfer, "M", 3)


@pytest.mark.parametrize("site", ["Boston", "Turku", "EMBL"])
def test_private_replicate_recovery_and_exclusion(site):
    values, outcomes = panels(site)
    record = transfer._outcomes(site, dummy(), outcomes)
    np.testing.assert_equal(record["mask"], outcomes["primary"][1])
    take = record["mask"]
    for key in ("y", "replicates", "omissions"):
        assert np.isnan(record[key][~take]).all()
    np.testing.assert_allclose(record["y"][take], values[take].mean(1), atol=1e-14)
    if site == "EMBL":
        assert record["omissions"].shape == (5, 0)
        np.testing.assert_equal(record["replicates"][:, 0], record["y"])
    else:
        np.testing.assert_allclose(record["replicates"][take], values[take], atol=1e-14)
        for i in range(3):
            np.testing.assert_equal(record["omissions"][take, i], outcomes[f"omit{i+1}"][0][take])


def test_failure_on_discrepant_panels():
    for error in ("mask", "value", "rna", "extra"):
        _, bank = panels("Boston")
        if error == "mask":
            bank["omit1"][1][1] = True
        elif error == "value":
            bank["omit2"][0][0] = 100.
        elif error == "extra":
            bank["unused"] = bank["primary"]
        else:
            for _, take in bank.values():
                take[1] = True
        with pytest.raises(ValueError):
            transfer._outcomes("Boston", dummy(), bank)


def test_wrong_predictive_inputs():
    for key, value in [("genes", np.array(list("ABCEE"))), ("minutes", np.array([24])),
                       ("names", ["assembly", "zero", "zero"]), ("y", np.zeros(5)),
                       ("valid", np.ones(5, bool)), ("rna", np.array([.4, np.nan, 0., 1., -2.]))]:
        with pytest.raises(ValueError):
            transfer._check_input(dict(dummy(), **{key: np.asarray(value)}))
    padded = dummy()
    padded["predictions"][0, 1] = 1.
    with pytest.raises(ValueError):
        transfer._check_input(padded)


def save(path, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **values)
    return sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    inputs, score, folds = {}, {}, {k: {} for k in transfer.SITES}
    for i, site in enumerate(transfer.SITES):
        rna = dummy(i)
        inputs[site] = save(root/"inputs"/(site+".npz"), rna)
        answer = transfer._outcomes(site, rna, panels(site, i)[1])
        score[site] = save(root/"score_only"/(site+".npz"), answer)
        for held in transfer.SITES:
            if site != held:
                folds[held][site] = save(root/"folds"/held/(site+".npz"),
                                         {k: answer[k] for k in transfer.TRAIN})
    receipt = dict(study=712, plan=transfer.PLAN, code=transfer.digest(transfer.Path(transfer.__file__)),
                   inputs=inputs, score_only=score, folds=folds)
    (root/"issued.json").write_text(json.dumps(receipt))
    return transfer.digest(root/"issued.json")


def test_physical_training_isolation(tmp_path):
    import shutil
    vault = tmp_path/"vault"
    pin = snapshot(vault)
    for i, held in enumerate(transfer.SITES):
        allowed = transfer.permitted_paths(vault, held)
        assert len(allowed) == 6 and all("score_only" not in p.parts for p in allowed)
        only = tmp_path/held
        for path in allowed:
            dest = only/path.relative_to(vault)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        target, training = transfer.training_view(only, held, pin)
        assert set(training) == set(transfer.SITES)-{held}
        assert set(target) == set(dummy())
        assert not any(key in target for key in ("mask", "y", "replicates", "omissions"))
        np.testing.assert_equal(target["predictions"], dummy(i)["predictions"])
        for site in training:
            answer = transfer.load_answers(vault, site, pin)
            for key in ("mask", "y", "replicates"):
                np.testing.assert_equal(training[site][key], answer[key])
            assert "omissions" not in training[site]
    with pytest.raises(ValueError):
        transfer.training_view(vault, "unregistered", pin)


def test_check_digests_and_allowed_files(tmp_path):
    pin = snapshot(tmp_path)
    (tmp_path/"score_only"/"Boston.npz").write_bytes(b"forbidden")
    assert set(transfer.rna_views(tmp_path, pin)) == set(transfer.SITES)
    with pytest.raises(ValueError):
        transfer.load_answers(tmp_path, "Boston", pin)
    (tmp_path/"folds"/"EMBL"/"Boston.npz").write_bytes(b"my held lab")
    transfer.training_view(tmp_path, "Boston", pin)
    with pytest.raises(ValueError):
        transfer.training_view(tmp_path, "EMBL", pin)
    with pytest.raises(ValueError):
        transfer.rna_views(tmp_path, "untrusted")


def test_mae_after_mixing_and_mask():
    panel = dummy()
    _, bank = panels("Boston")
    y, mask = bank["primary"]
    choices = [(1, 1, 1.), (1, 2, .25), (2, 0, .75), (0, 2, .5)]
    direct = [np.mean([abs(w*panel["predictions"][j,k]+(1-w)*panel["predictions"][l,k]-y[k])
                       for k in np.flatnonzero(mask)]) for j, l, w in choices]
    actual = transfer._maes(panel["predictions"], y, mask, choices, chunk=2)
    np.testing.assert_allclose(actual, direct, atol=1e-14)
