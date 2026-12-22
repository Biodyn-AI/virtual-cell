from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_hillis_reporter_assignment import assign_channels, site_for_peptide


def test_two_disjoint_site_sets_recover_channel_map_despite_loading_changes():
    rng = np.random.default_rng(17)
    intensities = np.exp(rng.normal(0, 0.8, size=(18, 11)))
    indices = [6, 1, 8, 7, 0, 10, 2, 4, 5, 9]
    source = intensities[:, indices] * np.arange(1, 11)
    names = ["DMSO", "5m EGF", "24h EGF", "48h EGF"] + [f"inhibitor {i}" for i in range(6)]
    receipt = assign_channels([f"site{i:02d}" for i in range(18)], source, intensities, names)
    assert receipt["accepted"]
    assert receipt["fit"]["map"]["DMSO"] == "129C"
    assert receipt["fit"]["map"]["24h EGF"] == "130C"
    assert not set(receipt["fit_sites"]) & set(receipt["holdout_sites"])


def test_missing_controls_and_indistinguishable_raw_channels_do_not_pass():
    table = np.arange(1, 1 + 8 * 4).reshape(8, 4)
    raw = np.ones((8, 11))
    names = ["DMSO", "24h EGF", "5m EGF", "48h EGF"]
    assert not assign_channels(list("abcdefg"), table[:7], raw[:7], names)["accepted"]
    assert not assign_channels(list("abcdefgh"), table, raw, names)["accepted"]


def test_localization_requires_recorded_tyrosine_and_single_phosphotyrosine():
    peptide = ET.fromstring('<Peptide><PeptideSequence>AYYRK</PeptideSequence><Modification location="2" monoisotopicMassDelta="79.966331"/></Peptide>')
    assert site_for_peptide(peptide, "TEST", 21) == "TEST_22"
    peptide.append(ET.fromstring('<Modification location="3" monoisotopicMassDelta="79.966331"/>'))
    assert site_for_peptide(peptide, "TEST", 21) is None


def test_same_scan_with_competing_deposited_tyrosine_assignments_is_excluded(tmp_path):
    import gzip
    from audit_hillis_reporter_assignment import site_scans

    db = '<DBSequence accession="P12345" id="db"><cvParam accession="MS:1001088" value="Example GN=TEST PE=1"/></DBSequence>'
    peptide = '<Peptide id="p"><PeptideSequence>YY</PeptideSequence><Modification location="1" monoisotopicMassDelta="79.966331"/></Peptide>'
    evidence = ''.join(f'<PeptideEvidence id="e{n}" dBSequence_ref="db" peptide_ref="p" start="{n}"/>' for n in (25, 40))
    def spectrum(scan, site):
        return f'<SpectrumIdentificationResult spectrumID="scan={scan}"><SpectrumIdentificationItem rank="1" passThreshold="true" experimentalMassToCharge="450" calculatedMassToCharge="450"><cvParam name="Mascot:score" value="25"/><PeptideEvidenceRef peptideEvidence_ref="e{site}"/></SpectrumIdentificationItem></SpectrumIdentificationResult>'
    folder = tmp_path / 'ids.xml.gz'
    folder.write_bytes(gzip.compress(('<mz>' + db + peptide + evidence + spectrum(1, 25) + spectrum(1, 40) + spectrum(2, 25) + '</mz>').encode()))
    assert site_scans(folder, {"TEST_25", "TEST_40"}) == {2: "TEST_25"}


def test_published_psm_filters_preserve_the_named_controls():
    from audit_hillis_reporter_assignment import submitted_psm_admissible
    item = ET.fromstring('<SpectrumIdentificationItem rank="1" passThreshold="true" experimentalMassToCharge="700.003" calculatedMassToCharge="700"><cvParam name="Mascot:score" value="15"/></SpectrumIdentificationItem>')
    assert submitted_psm_admissible(item)
    item.find('cvParam').set('value', '14.99')
    assert not submitted_psm_admissible(item)
    item.find('cvParam').set('value', '17')
    item.set('experimentalMassToCharge', '700.009')
    assert not submitted_psm_admissible(item)
