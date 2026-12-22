"""Synthetic Cell Ranger archives for the six-input pattern experiment."""
import h5py
import numpy as np
import pytest

from scripts import repeat_six_sources as reader


PANEL = ('CD3', 'CD25', 'CD27', 'CD45RO', 'CD127', 'CD279',
         'CD4', 'CD8', 'CD14', 'CD19', 'CD56', 'CD45RA')
KEYS = ['TCG-2', 'AAA-1', 'AAA-2', 'TCG-1']


def example(tmp_path, site='RAG'):
    aliases = {'CD279': 'PD-1', 'CD8': 'CD8a'} if site == 'Osaka' else {}
    labels = ['CD3', *(aliases.get(k, k) for k in PANEL[::-1])]
    path = tmp_path / 'cells.h5'
    with h5py.File(path, 'w') as archive:
        group = archive.create_group('matrix')
        group['shape'] = [13, 4]
        group['barcodes'] = np.array(KEYS, dtype='S')
        group['features/name'] = np.array(labels, dtype='S')
        group['features/feature_type'] = np.array(['Gene Expression'] + ['Antibody Capture']*12, dtype='S')
        # Row indices within a cell need not be sorted. Cell 1 is empty.
        group['indptr'] = np.array([0, 4, 4, 6, 9], dtype='uint64')
        group['indices'] = np.array([12, 0, 5, 7, 5, 12, 7, 12, 5], dtype='uint32')
        group.create_dataset('data', data=[5., np.nan, 3., 9., 7., 8., 4., 2., np.inf],
                             compression='gzip')
    return path


@pytest.mark.parametrize('site', ['Osaka', 'RAG'])
def test_exact_panel_and_sparse_order_across_chunks(tmp_path, monkeypatch, site):
    path = example(tmp_path, site)
    monkeypatch.setattr(reader, 'BLOCK', 3)
    assert reader.INPUTS + reader.TARGETS == PANEL
    assert reader.features(path, site) == dict(zip(PANEL, range(12, 0, -1)))
    assert reader.barcodes(path) == KEYS
    actual = reader.read_counts(path, KEYS[::-1], site, ['CD279', 'CD3', 'CD45RA'])
    assert actual.dtype == np.int32
    np.testing.assert_array_equal(actual, [[4, 2, 0], [0, 8, 0], [0, 0, 0], [9, 5, 0]])
    np.testing.assert_array_equal(reader.read_counts(path, KEYS[:3], site, ['CD8']), [[3], [0], [7]])
    with pytest.raises(ValueError):
        reader.read_counts(path, KEYS, site, ['CD8'])


def test_empty_selection_and_variable_length_strings(tmp_path):
    path = example(tmp_path)
    with h5py.File(path, 'r+') as archive:
        del archive['matrix/barcodes']
        archive['matrix/barcodes'] = KEYS
    assert reader.barcodes(path) == KEYS
    np.testing.assert_array_equal(reader.read_counts(path, [KEYS[0]], 'RAG', ['CD3']), [[5]])
    assert reader.read_counts(path, [], 'RAG', reader.INPUTS).shape == (0, 6)
    assert reader.read_counts(path, KEYS, 'RAG', []).shape == (4, 0)


def test_reject_different_or_ambiguous_feature_dictionary(tmp_path):
    path = example(tmp_path)
    for site in ('Osaka', 'Other'):
        with pytest.raises(ValueError):
            reader.features(path, site)
    with h5py.File(path, 'r+') as archive:
        archive['matrix/features/feature_type'][0] = b'Antibody Capture'
    with pytest.raises(ValueError):
        reader.features(path, 'RAG')
    with h5py.File(path, 'r+') as archive:
        archive['matrix/features/feature_type'][0] = b'Gene Expression'
        archive['matrix/features/name'][1] = b'CD45'
    with pytest.raises(ValueError):
        reader.read_counts(path, KEYS, 'RAG', ['CD3'])


def test_reject_missing_duplicate_or_malformed_keys(tmp_path):
    path = example(tmp_path)
    for cells, markers in [(['TCG'], ['CD3']), (['TCG-21'], ['CD3']), (['AAA-1\0'], ['CD3']),
                           (KEYS*2, ['CD3']),
                           (KEYS, ['CD8a']), (KEYS, ['CD3', 'CD3']), (KEYS, ['CD45'])]:
        with pytest.raises(ValueError):
            reader.read_counts(path, cells, 'RAG', markers)
    for key in [KEYS[3], '', '   ', 'X Y']:
        with h5py.File(path, 'r+') as archive:
            archive['matrix/barcodes'][1] = key
        with pytest.raises(ValueError):
            reader.barcodes(path)
        with pytest.raises(ValueError):
            reader.read_counts(path, KEYS[:1], 'RAG', ['CD3'])


@pytest.mark.parametrize('name,index,value', [
    ('shape', 0, 14), ('shape', 1, 3), ('indptr', 1, 5), ('indptr', 4, 8),
    ('indices', 0, 13), ('indices', 2, 12), ('data', 0, -.5), ('data', 0, 1.5),
    ('data', 0, 2**31), ('data', 0, np.nan),
])
def test_reject_invalid_csc_and_requested_counts(tmp_path, name, index, value):
    path = example(tmp_path)
    with h5py.File(path, 'r+') as archive:
        archive['matrix/' + name][index] = value
    with pytest.raises(ValueError):
        reader.read_counts(path, KEYS, 'RAG', ['CD3'])
