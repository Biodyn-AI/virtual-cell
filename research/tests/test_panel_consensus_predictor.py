import hashlib
import json

import numpy as np
import pytest
import torch

from scripts import panel_consensus_predictor as cli
from scripts import repeat_panel_consensus as consensus
from scripts import surface_panel_predictor as previous
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_network import GRID, SurfaceEstimator
from scripts.repeat_surface_predict import forecast, inputs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packet():
    rng = np.random.default_rng(128)
    return dict(x=rng.poisson(3, (128, 20)), y=rng.poisson(8, (128, 7)),
                query=rng.poisson(5, (768, 20)), ids=np.arange(128, 896), reference_ids=np.arange(128),
                backbone=previous.BACKBONE, markers=previous.TARGETS)


def test_cpu_cli_matches_previous_predictor_and_direct_consensus(tmp_path, monkeypatch):
    torch.manual_seed(100)
    torch.set_num_threads(2)
    source, output, cache = (tmp_path/name for name in ('input.npz', 'prediction.npz', 'cached.npz'))
    sample = packet()
    np.savez(source, **sample)
    cdf = np.broadcast_to(np.linspace(0, 1, len(GRID)-1, dtype='f'), (768, 7, len(GRID)-1))
    np.savez(cache, cdf=cdf, ids=sample['ids'], source=digest(source))

    # Real architecture and checkpoint loaders, but entirely synthetic weights and coefficients.
    for name in previous.WEIGHTS[2:]:
        if name.startswith(('mixture', 'binding')):
            model = CaptureEstimator(head='mixture')
        else:
            model = CaptureEstimator() if name.startswith('capture') else SurfaceEstimator()
        torch.save(model.state_dict(), tmp_path/(name+'.pt'))
    hashes = {}
    for mode in ('depth', *consensus.MODES):
        path = tmp_path/f'{mode}_none.pt'
        torch.save(CaptureEstimator(head='mixture').state_dict(), path)
        hashes[path.name] = digest(path)
    depth_spec = tmp_path/'depth.json'
    depth_spec.write_text(json.dumps(dict(network_sha256=hashes.pop('depth_none.pt'),
                                          depth_corrected={'adapted': .31, 'kumo': .07})))
    load_depth = previous.depth_components
    monkeypatch.setattr(previous, 'depth_components', lambda path: load_depth(path, depth_spec))
    base = previous.SurfacePanelPredictor(tmp_path, cached=True, depth_weights=tmp_path)
    depth = base.apply(source, cache)['cdf']
    nets = consensus.models(tmp_path, 'none', hashes)
    field = dict(consensus.predict(nets, sample), depth_corrected=depth, kumo=cdf,
                 adapted=forecast(base.depth[0], *inputs(sample)))
    _, terms = consensus.columns(field, sample['query'])
    weights = {k: (i-12)*.001 for i, k in enumerate(terms)}
    expected = consensus.combine(field, sample['query'], weights)
    spec = tmp_path/'fit.json'
    spec.write_text(json.dumps(dict(weights=weights, hashes=hashes)))
    args = [tmp_path, source, output, '--cached-kumo', cache, '--spec', spec,
            '--depth-weights', tmp_path, '--consensus-weights', tmp_path]
    cli.main(list(map(str, args)))
    with np.load(output) as predicted:
        assert predicted['model'].item() == consensus.NOMINEE
        assert predicted['source'].item() == digest(source)
        assert predicted['cdf'].dtype == np.float32
        np.testing.assert_array_equal(predicted['ids'], sample['ids'])
        np.testing.assert_array_equal(predicted['markers'], sample['markers'])
        np.testing.assert_array_equal(predicted['grid'], GRID)
        np.testing.assert_array_equal(predicted['cdf'], expected)
        np.testing.assert_array_equal(predicted['median'], GRID[(expected < .5).sum(-1)])
    with pytest.raises(SystemExit):
        cli.main(list(map(str, args)))
    args[2] = tmp_path/'other.npz'
    (tmp_path/'contrast_none.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checkpoint'):
        cli.main(list(map(str, args)))
    assert not args[2].exists()


@pytest.mark.parametrize('bad', [
    {'ids': np.zeros(768)}, {'reference_ids': np.zeros(128)}, {'reference_ids': np.arange(768, 896)},
    {'query': np.ones((767, 20))}, {'markers': previous.TARGETS[::-1]},
    {'backbone': previous.BACKBONE[::-1]}, {'x': np.full((128, 20), -.2)}, {'observed': np.ones((768, 7))},
])
def test_reject_ambiguous_or_unmasked_inputs_before_model_use(tmp_path, bad):
    source = tmp_path/'input.npz'
    np.savez(source, **{**packet(), **bad})
    with pytest.raises(ValueError):
        cli.read_packet(source)


def test_missing_optional_labels_use_position_ids(tmp_path):
    source = tmp_path/'input.npz'
    np.savez(source, **{k: v for k, v in packet().items() if k in ('x', 'y', 'query')})
    values = cli.read_packet(source)
    np.testing.assert_array_equal(values['ids'], np.arange(768))


@pytest.mark.parametrize('bad', ['source', 'ids', 'cdf'])
def test_wrong_cache_rejected_before_loading_weights(tmp_path, bad):
    source, cache = tmp_path/'input.npz', tmp_path/'cache.npz'
    sample = packet()
    np.savez(source, **sample)
    public = dict(source=digest(source), ids=sample['ids'], cdf=np.zeros((768, 7, len(GRID)-1)))
    public[bad] = {'source': 'stale', 'ids': sample['ids'][::-1], 'cdf': np.ones((1, 7, 64))}[bad]
    np.savez(cache, **public)
    with pytest.raises(ValueError, match='Kumo'):
        cli.predict(tmp_path, source, tmp_path, tmp_path, cached_kumo=cache)
