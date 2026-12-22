from pathlib import Path
import gzip
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_native_reader_never_receives_any_tick_after_the_registered_measurement():
    from repeat_fibroblast_respiration_native import restrict_cycles

    d = ET.fromstring(
        "<Assay><AssayDataSet><RateSpans/><PlateTickDataSets/><CommandHistory/></AssayDataSet></Assay>"
    )
    data = d.find("AssayDataSet")
    for j in range(3):
        sp = ET.SubElement(data.find("RateSpans"), "RateSpan")
        ET.SubElement(sp, "StartTickIndex").text = str(2 * j)
        ET.SubElement(sp, "EndTickIndex").text = str(2 * j + 1)
        for k in range(2):
            ET.SubElement(data.find("PlateTickDataSets"), "Tick").text = (
                "available" if j < 2 else "HELD"
            )
        c = ET.SubElement(data.find("CommandHistory"), "Step")
        ET.SubElement(c, "CommandName").text = "Measure"
    restricted = gzip.decompress(restrict_cycles(gzip.compress(ET.tostring(d)), 2))
    assert b"HELD" not in restricted
    restored = ET.fromstring(restricted)
    assert len(restored.findall("AssayDataSet/PlateTickDataSets/Tick")) == 4
    assert len(restored.findall("AssayDataSet/CommandHistory/Step")) == 2


def test_pittsburgh_culture_ids_keep_density_and_glucose_out_of_donor_name():
    from repeat_fibroblast_respiration_pittsburgh import identity

    assert identity("847 30k") == ("FB847", "30k")
    assert identity("847 (Glu-)") == ("FB847", "(Glu-)")
    assert identity("854+") == ("FB854", "+")
    assert identity("826") == ("FB826", "standard")


def test_saved_active_view_selects_registered_blanks_without_removing_sample_wells():
    from repeat_fibroblast_respiration_native import apply_saved_reference

    doc = ET.fromstring("<Assay><Plate><Wells/></Plate><SessionData/></Assay>")
    for index in (0, 1, 11, 84, 95):
        well = ET.SubElement(doc.find("Plate/Wells"), "Well")
        ET.SubElement(well, "RowIndex").text = str(index // 12)
        ET.SubElement(well, "ColumnIndex").text = str(index % 12)
        group = ET.SubElement(well, "ParentGroup")
        ET.SubElement(group, "IsBackground").text = "false" if index == 1 else "true"
    session = ET.fromstring(
        "<Session><SelectedTabIndex>1</SelectedTabIndex><Visualizations/></Session>"
    )
    for name, indices in (
        ("QuickViewData", [0, 1, 11, 84, 95]),
        ("DiagnosticViewData", [11, 84, 95]),
    ):
        v = ET.fromstring(
            f"<{name}><BackgroundCorrection>true</BackgroundCorrection><WellsInCalculations/></{name}>"
        )
        for idx in indices:
            ET.SubElement(v.find("WellsInCalculations"), "int").text = str(idx)
        prop = ET.SubElement(session.find("Visualizations"), "XfeKeyValuePair")
        ET.SubElement(prop, "Value").text = ET.tostring(v, encoding="unicode")
    doc.find("SessionData").text = ET.tostring(session, encoding="unicode")
    report = apply_saved_reference(doc)
    assert report["selected_blank_indices"] == [11, 84, 95]
    assert report["view"] == "DiagnosticViewData"
    assert len(doc.findall("Plate/Wells/Well")) == 5
    assert [
        w.findtext("ParentGroup/IsBackground") for w in doc.findall("Plate/Wells/Well")
    ] == ["false", "false", "true", "true", "true"]
    import pytest

    bad = ET.fromstring("<Assay><SessionData>&lt;Session/&gt;</SessionData></Assay>")
    with pytest.raises(ValueError, match="saved Wave"):
        apply_saved_reference(bad)
