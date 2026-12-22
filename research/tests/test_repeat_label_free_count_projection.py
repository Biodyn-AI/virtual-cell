import io
import xml.etree.ElementTree as ET

import pytest
from repeat_label_free_count_projection import (
    Bangkok,
    ReadRanges,
    brightfield_page,
    permitted_reference,
)


def test_middle_focal_brightfield_page_follows_xml():
    xml = ET.fromstring(
        '<Pixels SizeZ="4"><Channel Name="H3342"/><Channel Name="Bright_100"/>'
        '<TiffData FirstC="1" FirstZ="2" FirstT="0" IFD="11"/></Pixels>'
    )
    assert brightfield_page(xml) == 11
    xml.find("Channel").set("Name", "brightfield")
    with pytest.raises(ValueError):
        brightfield_page(xml)


def test_only_calibration_labels_open_during_projection():
    assert permitted_reference({"role": "calibration"})
    assert not permitted_reference({"role": "held"})
    annotation = b"<annotation><object><name>U</name></object><object><name>R</name></object></annotation>"
    assert Bangkok.count(annotation) == 2


def test_range_reader_fetches_only_needed_slices_and_reuses_loaded_bytes():
    source = bytes(range(100))
    calls = []

    def fetch(start, end):
        calls.append((start, end))
        return source[start : end + 1]

    reader = ReadRanges(len(source), fetch, block=8)
    reader.seek(14)
    assert reader.read(3) == source[14:17]
    reader.seek(15)
    assert reader.read(2) == source[15:17] and calls == [(14, 21)]
    reader.seek(-3, io.SEEK_END)
    assert reader.read(9) == source[-3:]


def test_wageningen_roi_matches_inclusive_one_based_author_indexes():
    import numpy as np
    from repeat_label_free_count_projection import wageningen_roi

    a = np.arange(100 * 200).reshape(100, 200)
    assert np.array_equal(wageningen_roi(a), a[4:95, 9:190])


def test_original_tl_marker_defines_brightfield_despite_short_display_name():
    xml = ET.fromstring(
        '<Pixels SizeZ="4"><Channel Name="H3342" Fluor="Hoechst 33342"/>'
        '<Channel Name="TL 100x" Fluor="TL Brightfield"/>'
        '<TiffData FirstC="1" FirstZ="2" FirstT="0" IFD="11"/></Pixels>'
    )
    assert brightfield_page(xml) == 11
