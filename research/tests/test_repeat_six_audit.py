"""Synthetic Cell Ranger files with selected, excluded and structurally sparse entries."""
import h5py
import numpy as np
import pytest

from scripts.repeat_six_audit import audit


KEYS = ['AAA-2', 'EMPTY-1', 'AAA-1']
MARKERS = ('CD8', 'CD279', 'CD3')
COUNTS = np.array([[8, 6, 0], [0, 0, 0], [11, 0, 5]], dtype=np.int32)


def example(path, site):
    names = 'CD3 CD4 CD8 CD25 CD27 CD45RO CD127 CD279 CD14 CD19 CD56 CD45RA'.split()
    if site == 'Osaka':
        names[2], names[7] = 'CD8a', 'PD-1'
    with h5py.File(path, 'w') as archive:
        group = archive.create_group('matrix')
        group['features/name'] = [*names, 'CD3']
        group['features/feature_type'] = ['Antibody Capture']*12 + ['Gene Expression']
        group['barcodes'] = np.array(['AAA-1', 'EMPTY-1', 'SKIP-1', 'AAA-2'], dtype='S')
        group['shape'] = [13, 4]
        group['indptr'] = np.array([0, 4, 4, 5, 7], dtype=np.uint64)
        group['indices'] = np.array([12, 2, 0, 4, 7, 7, 2], dtype=np.uint32)
        group.create_dataset('data', data=[np.nan, 11., 5., -4., np.inf, 6., 8.], compression='gzip')
    return path


@pytest.mark.parametrize('site', ['RAG', 'Osaka'])
def test_order_and_exclusive_value_selection(tmp_path, monkeypatch, site):
    path = example(tmp_path/'cells.h5', site)
    addresses = []
    original = h5py.Dataset.__getitem__

    def trace(dataset, key, *args, **kwargs):
        if dataset.name == '/matrix/data':
            addresses.extend(np.atleast_1d(np.arange(7)[key]))
        return original(dataset, key, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, '__getitem__', trace)
    audit(path, site, KEYS, MARKERS, COUNTS)
    assert addresses == [1, 2, 5, 6]
    audit(path, site, ['EMPTY-1'], MARKERS, COUNTS[1:2])
    assert addresses == [1, 2, 5, 6]
    for keys, markers, observed in [(KEYS[::-1], MARKERS, COUNTS), (KEYS, MARKERS[::-1], COUNTS),
                                    (KEYS, MARKERS, COUNTS+1), (KEYS, MARKERS, COUNTS[:-1]),
                                    (KEYS, ('CD3',)*3, COUNTS), (['AAA-1']*3, MARKERS, COUNTS),
                                    (['AAA', *KEYS[1:]], MARKERS, COUNTS)]:
        with pytest.raises(ValueError):
            audit(path, site, keys, markers, observed)
    with pytest.raises(ValueError):
        audit(path, 'RAG' if site == 'Osaka' else 'Osaka', KEYS, MARKERS, COUNTS)


@pytest.mark.parametrize('name,index,bad', [
    ('features/feature_type', 12, 'Antibody Capture'), ('barcodes', 2, b'AAA-1'),
    ('indptr', 2, 1), ('indices', 3, 0), ('indices', 1, 2**32-1),
    ('data', 1, 11.5), ('data', 2, 2**31), ('data', 2, np.nan),
])
def test_tampering(tmp_path, name, index, bad):
    path = example(tmp_path/'cells.h5', 'Osaka')
    with h5py.File(path, 'r+') as archive:
        archive['matrix/'+name][index] = bad
    with pytest.raises(ValueError):
        audit(path, 'Osaka', KEYS, MARKERS, COUNTS)


def test_require_integer_dimensions(tmp_path):
    path = example(tmp_path/'cells.h5', 'RAG')
    with h5py.File(path, 'r+') as archive:
        del archive['matrix/shape']
        archive['matrix/shape'] = [13., 4.]
    with pytest.raises(ValueError):
        audit(path, 'RAG', KEYS, MARKERS, COUNTS)
