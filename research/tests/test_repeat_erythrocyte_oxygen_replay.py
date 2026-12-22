import numpy as np
from openpyxl import Workbook
from repeat_erythrocyte_oxygen_replay import physical_saturations, subject_mae


def test_independent_reader_physically_links_person_and_event_and_rejects_bad_so2(
    tmp_path,
):
    book = Workbook()
    sheet = book.active
    sheet["A2"], sheet["I2"], sheet["S2"] = 44, "44-2", 99.1
    book.save(tmp_path / "Davis.xlsx")
    book = Workbook()
    sheet = book.active
    sheet["A4"], sheet["AR4"], sheet["AS4"] = 3, 92, 130
    book.save(tmp_path / "Istanbul.xlsx")
    actual = physical_saturations(tmp_path)
    assert actual["Davis/44/2"] == ("S2", 99.1)
    assert actual["Istanbul/3/1"] == ("AR4", 92)
    assert np.isnan(actual["Istanbul/3/2"][1])


def test_macroaveraging_gives_equal_weight_to_people_with_different_sample_counts():
    forecasts = np.array([[4, 6, 8], [1, 2, 0]])
    np.testing.assert_allclose(
        subject_mae(forecasts, [2, 4, 2], ["a", "a", "b"]), [4.0, 1.75]
    )
