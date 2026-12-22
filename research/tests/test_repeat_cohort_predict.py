from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import torch

from scripts import repeat_cohort_predict as cohort
from scripts import repeat_review_predict as review
from scripts.repeat_percentile_cohort import correct
from scripts.repeat_percentile_cohort_controls import features
from scripts.repeat_percentile_site_training import adapt


def packet(seed):
    rng = np.random.default_rng(seed)
    x, y = rng.integers(0, 9, (2, 128, 6))
    query = rng.integers(0, 15, (seed+4, 6))
    x[0] = query[0] = 0
    return dict(x=x, y=y, query=query, ids=128+np.arange(len(query)), reference_ids=np.arange(128),
                inputs=np.array(review.INPUTS), targets=np.array(review.TARGETS))


class Count(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(value))

    def forward(self, reference, query):
        location = query.sum(-1, keepdim=True)*self.scale + reference[:, :, 20:].mean(1, True)*.1
        return (torch.linspace(-2., 2., 64)-location.unsqueeze(-1)).sigmoid()


class Direct(torch.nn.Module):
    def forward(self, x):
        return x/(1+x), None


def models():
    original = {('mixed', i): Direct().eval() for i in range(2)}
    for i, key in enumerate(('observed', 'distilled', 'continued', 'contextual')):
        for j in range(2):
            original[key, j] = Count(.01*(i+1) + .002*j).eval()
    return original, (Count(.015).eval(), Count(.028).eval())


def test_loader_verifies_each_parent_before_using_it(tmp_path, monkeypatch):
    prior, parents = models()
    monkeypatch.setattr(review, 'load', lambda path: prior)
    for i, parent in enumerate(parents):
        path = tmp_path/f'rank_{i}.pt'
        torch.save(parent.state_dict(), path)
        path.with_suffix('.sha256').write_text(sha256(path.read_bytes()).hexdigest()+'\n')
    original, loaded = cohort.load(tmp_path)
    assert original is prior
    for i, parent in enumerate(loaded):
        assert not parent.training and parent is not original['observed', i]
        assert torch.equal(parent.scale, parents[i].scale)
    assert prior['observed', 0].scale.item() == pytest.approx(.01)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        cohort.load(tmp_path)


def test_validate_entire_bank_before_training():
    first, second = packet(1), packet(2)
    for bad in ([first], [first, deepcopy(first)], [first, dict(second, extra=np.ones(1))],
                [first, dict(second, targets=second['inputs'])], [first, dict(second, x=second['x'][:16])]):
        with pytest.raises(ValueError):
            cohort.predict(None, bad)


def test_same_predictions_as_cross_fitted_review_and_separate_site_updates(monkeypatch):
    packets = [packet(1), packet(3)]
    original, parents = models()
    before = [p.scale.detach().clone() for p in parents]
    evidence = []

    def capture(x, y, q, direct, count):
        evidence.append((features(x, q), count, .75*count+.25*direct, y))
        return {'residual': direct[128:]}

    monkeypatch.setattr(review, 'update', capture)
    for sample in packets:
        review.predict(original, sample)
    expected = correct(*zip(*evidence))[0]['cohort_joint']
    states = []

    def tiny_fit(parent, x, y, seed):
        assert torch.get_num_threads() == 1
        assert seed == (498031, 498057)[len(states)]
        for values, name in [(x, 'x'), (y, 'y')]:
            np.testing.assert_array_equal(values, np.stack([p[name] for p in packets]))
        new = adapt(parent, x, y, seed, steps=2, batch=1)
        states.append(new)
        return new

    monkeypatch.setattr(cohort, 'adapt', tiny_fit)
    rng = torch.get_rng_state()
    threads = torch.get_num_threads()
    results = cohort.predict((original, parents), packets)
    assert torch.equal(rng, torch.get_rng_state()) and threads == torch.get_num_threads()
    assert len(states) == len(results) == 2
    for parent, saved in zip(parents, before):
        assert torch.equal(parent.scale, saved) and parent.scale.grad is None and not parent.training
    for row, sample, joint in zip(results, packets, expected):
        assert set(row) == {'ids', 'excluded_ids', 'markers', 'cohort_joint',
                            'site_rank', 'site_count', 'site_mix'}
        np.testing.assert_array_equal(row['markers'], review.TARGETS)
        np.testing.assert_array_equal(row['ids'], sample['ids'][1:])
        np.testing.assert_array_equal(row['excluded_ids'], sample['ids'][:1])
        np.testing.assert_array_equal(row['cohort_joint'], joint)
        ref = np.column_stack((np.insert(sample['x'], 4, 0, axis=1), sample['y']))
        query = np.insert(sample['query'][1:], 4, 0, axis=1)
        for key in ('rank', 'count'):
            forecasts = []
            for state in states:
                net = Count(state[key]['scale'].item()).eval()
                with torch.inference_mode():
                    forecasts.append(review.sparse(net, torch.Tensor(ref)[None], torch.Tensor(query)[None])[0])
            rank = review.count_ranks(torch.stack(forecasts).double().mean(0).numpy())
            np.testing.assert_array_equal(row['site_'+key], rank)
        np.testing.assert_array_equal(row['site_mix'], .5*joint+.25*(row['site_rank']+row['site_count']))


def test_cli_preserves_input_order_and_uses_a_new_directory(tmp_path, monkeypatch):
    paths = [tmp_path/'b.npz', tmp_path/'a.npz']
    for i, path in enumerate(paths):
        np.savez(path, **packet(i+1))
    monkeypatch.setattr(cohort, 'load', lambda directory: None)
    monkeypatch.setattr(cohort, 'predict', lambda nets, samples: [dict(ids=p['ids']) for p in samples])
    output = tmp_path/'new'
    args = [str(tmp_path), str(output)]
    with pytest.raises(ValueError):
        cohort.main(args+[str(paths[0]), str(tmp_path/'other'/'b.npz')])
    cohort.main(args+list(map(str, paths)))
    for i, path in enumerate(paths):
        with np.load(output/path.name) as saved:
            np.testing.assert_array_equal(saved['ids'], packet(i+1)['ids'])
    with pytest.raises(FileExistsError):
        cohort.main(args+list(map(str, paths)))
