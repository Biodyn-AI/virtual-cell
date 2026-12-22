import hashlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from scripts import repeat_diverse_predict as deploy
from scripts import repeat_percentile_learning as training


@pytest.fixture
def example(tmp_path):
    torch.set_num_threads(1)
    nets = []
    with torch.random.fork_rng(devices=[]):
        for seed in training.SEEDS:
            torch.manual_seed(seed)
            net = training.Network("direct").eval()
            nets.append(net)
            path = tmp_path / f"diverse_{seed}.pt"
            torch.save({"many_direct": training.Network("direct").state_dict(),
                        "many_mix": net.state_dict()}, path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            path.with_suffix(".sha256").write_text(f"{sha}  {path.name}\n")
    return nets


def original(nets, counts):
    with torch.inference_mode():
        cells = torch.tensor(counts, dtype=torch.float32)[None]
        return torch.stack([net(cells)[0][0] for net in nets]).double().mean(0).numpy()


def test_exact_replay_ties_and_reused_models(tmp_path, example):
    models = deploy.load(tmp_path)
    assert deploy.INPUTS == ("CD3", "CD25", "CD27", "CD45RO", "CD127", "CD279")
    assert deploy.TARGETS == ("CD4", "CD8", "CD14", "CD19", "CD56", "CD45RA")
    for n in (2, 67, 768):
        x = np.random.default_rng(n).integers(0, 7, (n, 6), dtype=np.int32)
        x[:, 2] = 0
        x[:, 5] = 1
        x[1] = x[0]
        for counts in (x, np.asfortranarray(x)):
            actual = deploy.predict(models, counts)
            assert actual.dtype == np.float64 and actual.shape == (n, 6)
            np.testing.assert_array_equal(actual, original(example, counts))


def test_cli_runs_outside_repo_without_training_source(tmp_path, example):
    x = np.arange(60, dtype=np.uint16).reshape(10, 6)
    ids = np.array([f"cell_{i}" for i in reversed(range(len(x)))])
    source, output = tmp_path / "input.npz", tmp_path / "output.npz"
    np.savez(source, counts=x, markers=deploy.INPUTS, ids=ids)
    subprocess.run([sys.executable, "-I", "-B", deploy.__file__, tmp_path, source, output],
                   check=True, cwd=tmp_path)
    with np.load(output, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["markers"], deploy.TARGETS)
        np.testing.assert_array_equal(saved["ids"], ids)
        np.testing.assert_array_equal(saved["predictions"], original(example, x))
    with pytest.raises(FileExistsError):
        deploy.run(tmp_path, source, output)


@pytest.mark.parametrize("flaw", ["markers", "missing", "duplicate", "ids"])
def test_bad_identity_or_marker_order(tmp_path, example, flaw):
    source, output = tmp_path / "input.npz", tmp_path / "output.npz"
    sample = dict(counts=np.ones((4, 6), dtype=int), markers=deploy.INPUTS)
    if flaw == "markers":
        sample["markers"] = deploy.INPUTS[::-1]
    elif flaw == "missing":
        del sample["markers"]
    else:
        sample["ids"] = [1, 1, 2, 3] if flaw == "duplicate" else [1, 2]
    np.savez(source, **sample)
    with pytest.raises(ValueError):
        deploy.run(tmp_path, source, output)
    assert not output.exists()


def test_invalid_counts_are_never_silently_removed(tmp_path, example):
    models = deploy.load(tmp_path)
    x = np.ones((3, 6), dtype=int)
    for invalid in [x[:1], x[:, :-1], x[None], -x, x*.5, np.vstack([x, x[0]*0])]:
        with pytest.raises(ValueError):
            deploy.predict(models, invalid)
    with pytest.raises(ValueError):
        deploy.predict(models[:1], x)


@pytest.mark.parametrize("flaw", ["tamper", "missing arm", "nonfinite"])
def test_fail_on_invalid_checkpoint(tmp_path, example, flaw):
    path = tmp_path / "diverse_226057.pt"
    if flaw == "tamper":
        path.write_bytes(b"changed")
    else:
        state = example[-1].state_dict()
        state["start.bias"][0] = torch.nan
        torch.save({"direct" if flaw == "missing arm" else "many_mix": state}, path)
        path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        deploy.load(tmp_path)
