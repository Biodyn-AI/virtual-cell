"""Permitted XML columns and row indices, independent of any assay entry."""
from io import BytesIO

import pytest

from scripts import systems_site_reference_rows as rows


def test_row_reader_crosses_chunks_without_order_or_index_changes():
    raw=b'<worksheet><sheetData><row r="7" a="x"><c/></row>\n<row r="9">q</row></sheetData>'
    for size in (1,7,10,101):
        values=list(rows.raw_rows(BytesIO(raw),size))
        assert values==[(7,b"<c/>"),(9,b"q")]


def test_projection_skips_invalid_bytes_in_measurement_fields():
    body=b'<c r="A7" t="s"><v>7</v></c><c r="F7"><v>\xff</v></c><c r="G7"><v>65</v></c>'
    assert rows.columns(body,7,"AG",{7:"safe"})==("safe",65.)
    with pytest.raises(ValueError):
        rows.columns(body,8,"A",{7:"safe"})


def test_unit_backbones_and_thresholds():
    assert rows.global_key("K.AM*TTQ.R")=="AMTTQ"
    assert rows.global_key("A.BB.YY.T") is None
    assert rows.global_key("ACDE") is None
    assert rows.global_key("K.S*T*.Y") is None
