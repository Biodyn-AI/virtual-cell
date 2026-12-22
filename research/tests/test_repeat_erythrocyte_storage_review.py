import io

from openpyxl import Workbook
from repeat_erythrocyte_storage_review import xlsx_cells


def test_xml_reader_preserves_literal_labels_numbers_and_missing_cells():
    book = Workbook()
    book.active.title = "primary"
    book.active["B2"] = "donor"
    book.active["D4"] = 6.4
    b = io.BytesIO()
    book.save(b)
    assert xlsx_cells(b.getvalue(), "primary", {"B2", "D4", "C5"}) == {
        "B2": "donor",
        "D4": 6.4,
    }
