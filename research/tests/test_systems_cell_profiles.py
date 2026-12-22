"""Synthetic controls for the study 775 identifier and measurement boundary."""
from io import StringIO
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.systems_cell_profiles import axis, profiles, table

HGNC = """hgnc_id\tsymbol\tensembl_gene_id\tstatus\tlocus_group
HGNC:2\tB\tENSG00000000002\tApproved\tprotein-coding gene
HGNC:1\tA\tENSG00000000001\tApproved\tprotein-coding gene
HGNC:3\tC\t\tApproved\tprotein-coding gene
HGNC:4\tD\tENSG00000000004\tApproved\tprotein-coding gene
HGNC:5\tE\tENSG00000000005\tWithdrawn\tprotein-coding gene
HGNC:6\tF\tENSG00000000006\tApproved\tpseudogene
"""
HEADER = 'Gene\tGene name\tCell type\tnCPM\n'
ROWS = """ENSG00000000001\tA\tz\t0
ENSG00000000002\tb\ta\t3
ENSG00000000005\tC\tz\t7
ENSG00000000001\tA\ta\t1.2
ENSG00000000001\tA\tm\tNA
"""


def build(rows=ROWS, header=HEADER, columns=3, ids=3):
    roster = axis(StringIO(HGNC), list('ABCD'))
    return profiles(StringIO(header+rows), roster, ('Cell type','nCPM'), columns, ids)


def test_exact_identity_sparse_rows_and_two_way_audit():
    values, names, source, coding, stats = build()
    assert list(names) == ['a','m','z']
    expected = np.full((4,3), np.nan)
    expected[0,[0,2]] = [1.2,0]
    np.testing.assert_array_equal(values, expected)
    assert [row['status'] for row in source] == ['matched','symbol_conflict','outside_axis']
    assert [row['status'] for row in coding] == [
        'matched','symbol_conflict','no_ensembl','absent']
    assert stats['rows'] == 5
    assert stats['excluded_rows'] == 2
    assert stats['source_grid_absent'] == 4
    assert stats['matched_missing_values'] == 1
    assert stats['measured'] == 2 and stats['zeros'] == 1
    assert stats['missing'] == 10


@pytest.mark.parametrize('bad', [
    HGNC.replace('HGNC:2','HGNC:1'), HGNC.replace('ENSG00000000002','ENSG00000000001'),
    HGNC.replace('ENSG00000000002','ENSG00000000002.1'), HGNC.replace('\tB\t','\tA\t'),
])
def test_ambiguous_or_malformed_axis(bad):
    with pytest.raises(ValueError):
        axis(StringIO(bad),list('ABCD'))


def test_reordered_reference_axis():
    with pytest.raises(ValueError):
        axis(StringIO(HGNC),list('BACD'))


@pytest.mark.parametrize('rows', [
    ROWS + ROWS.splitlines(True)[1], ROWS + 'ENSG00000000002\tB\tm\t1\n',
    ROWS.replace('\t7\n','\t-1\n'), ROWS.replace('\t0\n','\tinf\n'),
    ROWS.replace('\t0\n','\tnan\n'), ROWS.replace('\tz\t','\t\t'),
    ROWS.replace('ENSG00000000001','ENSG1'), ROWS.replace('\tA\tz','\tA'),
])
def test_reject_bad_rows_even_for_unmatched_genes(rows):
    with pytest.raises(ValueError):
        build(rows)


def test_header_counts_and_single_member(tmp_path):
    with pytest.raises(ValueError):
        build(header=HEADER.replace('nCPM','nTPM'))
    with pytest.raises(ValueError):
        build(columns=4)
    with pytest.raises(ValueError):
        build(ids=4)
    archive = tmp_path/'cells.tsv.zip'
    with ZipFile(archive,'w') as stream:
        stream.writestr('cells.tsv',HEADER+ROWS)
        stream.writestr('other.tsv','')
    with pytest.raises(ValueError):
        table(archive, [], ('Cell type','nCPM'), 3, 3)
