"""Small public-style references with artificial genes, lines and measurements."""
from io import StringIO
import numpy as np
import pytest

from scripts import systems_egf_context as reference

HEADER = 'Gene\tGene name\tCell line\tTPM\tpTPM\tnTPM\n'
ROSTER = [('AA','HGNC:1','ENSG00000000001'),('BB','HGNC:2','ENSG00000000002'),
          ('CC','HGNC:3','ENSG00000000003'),('DD','HGNC:4','')]
BODY = '''ENSG00000000002	BB	Y	99	98	0.2
ENSG00000000001	AA	Z	40	50	skipped
ENSG00000000001	AA	X	10	20	0
ENSG00000000001	AA	Y	54	9	NA
ENSG00000000003	OLD	X	0	0	7
ENSG00000000009	AA	X	1	2	10
'''


def project(text=HEADER+BODY,lines=('X','Y','Z')):
    return reference.project(StringIO(text),ROSTER,lines,4,('Z',))


def test_unique_mapping_numerical_column_and_explicit_exclusion():
    values,names,source,coding,stats = project()
    assert values.dtype==np.float32
    assert names.tolist()==['X','Y']
    expected = np.array([[0,np.nan],[np.nan,.2],[np.nan,np.nan],[np.nan,np.nan]],dtype=np.float32)
    np.testing.assert_array_equal(values,expected)
    assert [r['status'] for r in coding]==['matched','matched','symbol_conflict','no_ensembl']
    assert source[-1]['status']=='outside_axis'
    assert stats['rows']==5 and stats['source_grid_absent']==3
    assert stats['withheld_rows']=={'Z':1} and stats['raw_rows']==6
    assert stats['zeros']==1 and stats['measured']==2
    reference.verify(StringIO(HEADER+BODY),ROSTER,values,names,('Z',))
    expected[1,0] = 0.
    with pytest.raises(ValueError):
        reference.verify(StringIO(HEADER+BODY),ROSTER,expected,names,('Z',))
    values[0,0] = 1.
    with pytest.raises(ValueError):
        reference.verify(StringIO(HEADER+BODY),ROSTER,values,names,('Z',))


@pytest.mark.parametrize('bad', [
    HEADER.replace('nTPM','TPM')+BODY,
    HEADER+BODY.replace('0.2','-1'),
    HEADER+BODY.replace('0.2','inf'),
    HEADER+BODY.replace('0.2','1e60'),
    HEADER+BODY.replace('0.2','1e-60'),
    HEADER+BODY.replace('0.2','0.2\t0.4'),
    HEADER+BODY.replace('AA\tZ','ZZ\tZ'),
    HEADER+BODY.replace('AA\tZ','AA\tQ'),
    HEADER+BODY.replace('BB\tY','BB\tQ'),
    HEADER+BODY+BODY.splitlines(True)[1],
    HEADER+BODY+BODY.splitlines(True)[-1],
    HEADER+BODY+BODY.splitlines(True)[0],
    HEADER+BODY.replace(BODY.splitlines(True)[1],''),
])
def test_bad_provenance_schema_or_numbers(bad):
    with pytest.raises(ValueError):
        project(bad)


def test_wrong_roster():
    for lines in [('X','Y'),('Y','X','Z'),('X','X','Y','Z')]:
        with pytest.raises(ValueError):
            project(lines=lines)
