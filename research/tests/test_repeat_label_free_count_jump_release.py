from unittest.mock import patch

import pytest
from repeat_label_free_count_jump_release import measurements, release


def test_missing_joint_prediction_seal_cannot_open_an_original_measurement(tmp_path):
    with patch("repeat_label_free_count_jump_release.fetch") as original:
        with pytest.raises(FileNotFoundError):
            release(tmp_path, workers=1)
        original.assert_not_called()


def test_source_count_requires_matching_native_objects_and_edge_order():
    row = {"plate": "P", "well": "A01", "field": 1, "dna": "field.tif"}
    table = (
        "Metadata_Plate,Metadata_Well,Metadata_Site,FileName_OrigDNA,"
        "Count_Nuclei,Count_NucleiIncludingEdges,ImageNumber\n"
    )
    objects = b"ImageNumber,ObjectNumber\n1,2\n1,1\n2,1\n"
    assert (
        measurements(row, (table + "P,A01,1,field.tif,2,3,1\n").encode(), objects)[
            "object_recount"
        ]
        == 2
    )
    for invalid in ("P,A01,1,field.tif,1,2,1\n", "P,A01,1,field.tif,2,1,1\n"):
        with pytest.raises(ValueError):
            measurements(row, (table + invalid).encode(), objects)
