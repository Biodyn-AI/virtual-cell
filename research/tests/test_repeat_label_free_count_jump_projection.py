import pytest
from repeat_label_free_count_jump_projection import read_count, read_nuclei


def test_source_count_reads_only_unique_physical_field():
    row = {"plate": "P", "well": "A02", "field": "2", "dna": "abc/P_A02_F2.tif"}
    b = b"Metadata_Plate,Metadata_Well,Metadata_Site,FileName_OrigDNA,ImageNumber,Count_Nuclei,Count_NucleiIncludingEdges\nP,A02,1,other.tif,10,200,210\nP,A02,2,P_A02_F2.tif,11,4,5\n"
    assert read_count(b, row) == {"count": 4, "including_edges": 5, "image_number": 11}
    with pytest.raises(ValueError):
        read_count(b + b.splitlines(keepends=True)[-1], row)
    cells = b"ImageNumber,ObjectNumber\n10,1\n11,1\n11,2\n11,3\n11,4\n"
    assert read_nuclei(cells, 11) == 4
    with pytest.raises(ValueError):
        read_nuclei(cells + b"11,4\n", 11)
