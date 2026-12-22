"""Synthetic metadata tests. The HDF5 fixtures have no assay data arrays."""
import csv
import gzip
import struct
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import repeat_xvir_keys as xvir


def test_identifier_only_projection(tmp_path):
    def integer(value):
        return struct.pack('>i', value)

    def strings(values):
        return b''.join(integer(9)+integer(len(x))+x.encode() for x in values)

    cols = ('XVIR1-POOL-SCG2', 'P', 'P-X')
    header = b'X\n' + b''.join(map(integer, (3, 0, 0, 5))) + b'UTF-8' + integer(787)+integer(18)
    prefix = header+b''.join(integer(16)+integer(1)+strings([x]) for x in cols)
    prefix += integer(13)+integer(1)+integer(7)+b'\xff'*100
    labels = integer(5)+b'names'+integer(16)+integer(18)
    labels += strings(['library_id','CoLabs_patient','CoLabs_sample','pool_id'])+b'\xff'*20
    ids = integer(9)+b'row.names'+integer(16)+integer(1)+strings(['XVIR1-POOL-SCG2_cell'])
    path = tmp_path/'ids.rds'
    path.write_bytes(gzip.compress(prefix+labels+ids))
    assert list(xvir.identifier_rows(path,len(prefix),len(prefix+labels))) == [
        (*cols,7,'XVIR1-POOL-SCG2_cell')]
    with pytest.raises(ValueError):
        list(xvir.identifier_rows(path,len(prefix)+1,len(prefix+labels)))


def fixture(tmp_path):
    rows = []
    files = []
    for lib, pool, size in [(2,1,451),(3,1,445),(4,2,898)]:
        filename = tmp_path/f'GSM123{lib}_XVIR1-POOL-SCC{lib}.h5'
        name = f'XVIR1-POOL-SCG{lib}'
        ids = [f'{name}_cell{j}' for j in range(size)]
        rows.extend((name,'P','P-X',pool,key) for key in ids)
        with h5py.File(filename,'w') as stream:
            stream['unknown/barcodes'] = np.array(ids[::-1],dtype='S')
            stream['unknown/gene_names'] = np.array(xvir.HDF5,dtype='S')
        files.append(filename)
    panel = tmp_path/'panel.csv.gz'
    with gzip.open(panel,'wt') as stream:
        writer = csv.writer(stream)
        writer.writerow(['name'])
        writer.writerows([[marker] for marker in reversed(xvir.PANEL)])
    return rows, files, panel


def test_threshold_and_spanning_samples(tmp_path):
    rows, files, panel = fixture(tmp_path)
    audit = xvir.audit(rows, files, panel)
    assert audit['participants'] == 1 and audit['cells'] == 1794
    assert audit['multi_pool_samples'] == audit['multi_library_samples'] == 1
    assert audit['sample_pool']['units_ge_896'] == 2
    assert audit['sample_library']['units_ge_896'] == 1
    assert audit['sample_pool']['smallest_person_max'] == 898
    assert len(audit['mapping']) == 27


@pytest.mark.parametrize('bad', ['barcode','library','person','duplicate','pool','missing','marker'])
def test_rejects_bad_inputs(tmp_path,bad):
    rows, files, panel = fixture(tmp_path)
    lib, person, sample, pool, key = rows[0]
    if bad == 'barcode':
        rows[0] = (lib, person, sample, pool, key+'X')
    elif bad == 'library':
        rows[0] = (lib+'X', person, sample, pool, key)
    elif bad == 'person':
        rows[0] = (lib, 'Q', sample, pool, key)
    elif bad == 'duplicate':
        rows.append(rows[0])
    elif bad == 'pool':
        rows[0] = (lib, person, sample, pool+1, key)
    elif bad == 'missing':
        files.pop()
    else:
        with h5py.File(files[0], 'r+') as stream:
            stream['unknown/gene_names'][0] = b'REMOVED'
    with pytest.raises(ValueError):
        xvir.audit(rows, files, panel)
