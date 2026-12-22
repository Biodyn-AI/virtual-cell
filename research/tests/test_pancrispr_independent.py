import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pancrispr_independent import entrez, unique_patients, alias_key


def test_ids_use_last_parenthetical_and_never_approved_symbol_guess():
    assert entrez('MAPK1 (5594) [CERES]')=='5594'
    with pytest.raises(ValueError):entrez('MAPK1')


def test_canonical_patient_choice_excludes_screen_siblings_and_old_patient():
    rows=[('SC-B','1'),('SC-A','1'),('SC-C','2'),('SC-D','3')]
    assert unique_patients(rows,{'2'})=={'1':'SC-A','3':'SC-D'}
    assert alias_key('SangerModelID',' SIDM00015 ' )=='SIDM00015'
    assert alias_key('CellLineName','XYZ (7)')=='XYZ7'


def test_raw_block_lookup_follows_explicit_ids_and_requires_every_screen(tmp_path):
    import gzip,hashlib,json
    import numpy as np
    from pancrispr_independent import official_matrix
    stored=tmp_path/'raw.json.gz'
    def publish(payload):
        stored.write_bytes(gzip.compress(json.dumps(payload).encode()))
        manifest={'samples':['S1','S2'],'blocks':[{'name':stored.name,'sha256':hashlib.sha256(stored.read_bytes()).hexdigest()}]}
        (tmp_path/'requests.json').write_text(json.dumps(manifest))
    publish({'2':{'S1':3,'S2':None},'1':{'S2':2,'S1':1}})
    matrix,known=official_matrix(tmp_path,['S2','S1'],['1','2'])
    np.testing.assert_allclose(matrix,[[2,np.nan],[1,3]],equal_nan=True)
    np.testing.assert_array_equal(known,[[True,False],[True,True]])
    publish({'2':{'S1':3},'1':{'S2':2,'S1':1}})
    with pytest.raises(ValueError,match='Different screen IDs'):official_matrix(tmp_path,['S2','S1'],['1','2'])
