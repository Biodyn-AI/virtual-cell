import base64
import io
import json
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_myc_raw_spectra import extract


def small_acquisition():
    root = ET.Element("mzML", xmlns="urn:fixture")

    def cv(parent, code, value=""):
        return ET.SubElement(parent, "cvParam", accession=code, value=value)

    for scan, level in [(1, 1), (2, 2), (3, 2)]:
        spectrum = ET.SubElement(root, "spectrum", id=f"scan={scan}")
        cv(spectrum, "MS:1000511", str(level))
        cv(ET.SubElement(ET.SubElement(spectrum, "scanList"), "scan"), "MS:1000016", "1.5")
        if level == 2:
            precursor = ET.SubElement(
                ET.SubElement(spectrum, "precursorList"), "precursor", spectrumRef="scan=1"
            )
            selected = ET.SubElement(ET.SubElement(precursor, "selectedIonList"), "selectedIon")
            cv(selected, "MS:1000744", "500")
            cv(selected, "MS:1000041", "2")
            window = ET.SubElement(precursor, "isolationWindow")
            for key, v in (("MS:1000827", "500"), ("MS:1000828", "0.3"), ("MS:1000829", "0.3")):
                cv(window, key, v)
        arrays = ET.SubElement(spectrum, "binaryDataArrayList")
        for label, values in [("MS:1000514", [126.127726, 499.98]), ("MS:1000515", [113.0, 65.0])]:
            arr = ET.SubElement(arrays, "binaryDataArray")
            cv(arr, label)
            cv(arr, "MS:1000523")
            ET.SubElement(arr, "binary").text = base64.b64encode(struct.pack("<2d", *values)).decode()
    return io.BytesIO(ET.tostring(root))


def test_external_scan_set_excludes_every_other_spectrum_and_preserves_parent():
    mgf, records = io.StringIO(), io.StringIO()
    counts = extract(small_acquisition(), 23, ["SSDTEENVKRR"], mgf, records, requested_scans={3})
    observation = json.loads(records.getvalue())
    assert counts["selected"] == 1
    assert counts["requested_scans"] == [3]
    assert (observation["scan"], observation["parent_ref"]) == (3, "scan=1")
    assert observation["parent_peaks"] == [[499.98, 65.0]]
    assert observation["reporters"]["126"] == 113.0
    assert "SCANS=3" in mgf.getvalue() and "SCANS=2" not in mgf.getvalue()


def test_named_acquisition_must_exist():
    with pytest.raises(ValueError, match="absent"):
        extract(
            small_acquisition(), 23, ["SSDTEENVKRR"], io.StringIO(), io.StringIO(), requested_scans={4}
        )


def test_quantity_matched_new_scan_requires_its_named_sequence_and_both_q_values():
    from score_myc_new_native_sources import score_new

    background = [(f"CONTROL{i}", 0.005 + i / 100000, False) for i in range(200)]
    winner = {
        "plain_peptide": "SSDTEENVKRR",
        "e-value": "0.0001",
        "protein": "sp|P01106|MYC_HUMAN",
        "protein_count": "1",
        "ions_matched": "7",
        "modified_peptide": "mock",
        "xcorr": "2.1",
    }
    nominated = {(23, 17043): winner}
    output = score_new(background, nominated, {(23, 17043): [{"sequence": "SSDTEENVKRR"}]})
    assert output[0]["qualified_named_MYC"]
    assert output[0]["spectrum_q"] <= 0.01 and output[0]["peptide_q"] <= 0.01
    output = score_new(background, nominated, {(23, 17043): [{"sequence": "OTHER"}]})
    assert not output[0]["qualified_named_MYC"]
    output = score_new([], nominated, {(23, 17043): [{"sequence": "SSDTEENVKRR"}]})
    assert not output[0]["qualified_named_MYC"]


def test_named_peptidoform_has_its_own_measured_compatible_share():
    from score_myc_new_native_sources import score_new
    from extract_myc_raw_spectra import PROTON

    center = 500.0
    event = {
        "sequence": "ABC",
        "charge": 2,
        "isolation_center": center,
        "lower_offset": 0.3,
        "upper_offset": 0.3,
        "parent_peaks": [[center, 12], [center + 0.1, 8]],
    }
    winner = {
        "plain_peptide": "ABC",
        "e-value": ".001",
        "protein": "sp|P01106|MYC_HUMAN",
        "protein_count": "1",
        "ions_matched": "9",
        "modified_peptide": "A[reg]BC",
        "xcorr": "2",
        "calc_neutral_mass": str((center - PROTON) * 2),
    }
    row = score_new([], {(1, 2): winner}, {(1, 2): [event]})[0]
    assert row["winner_parent_share"]["0"]["10"] == pytest.approx(0.6)
    assert row["winner_calc_neutral_mass"] == pytest.approx((center - PROTON) * 2)
