from pathlib import Path
import io
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_myc_native_source_identification import small_acquisition
from prepare_hillis_native_myc import masked_mgf, hillis_settings


def test_whole_scan_mask_preserves_precursor_and_excludes_low_mass_reporters():
    out = io.StringIO()
    receipt = masked_mgf(small_acquisition(), "A", out)
    text = out.getvalue()
    assert receipt["MS1"] == 1 and receipt["MS2"] == 2 and receipt["written"] == 2
    assert text.count("BEGIN IONS") == 2 and "SCANS=3" in text
    assert "PEPMASS=500.00000000" in text and "CHARGE=2+" in text
    assert "499.980000 65" in text and "126.127" not in text


def test_settings_change_only_the_registered_chemistry_batch_and_isotope_conventions():
    original = "database_name = old\nadd_Nterm_peptide = 304.207146\nadd_K_lysine = 304.207146\nspectrum_batch_size = 6000\nisotope_error = 2 # documented\nvariable_mod01 = 15.994915 M\n"
    actual = hillis_settings(original, Path("/frozen/human.fasta"))
    assert "add_Nterm_peptide = 229.162932" in actual and "add_K_lysine = 229.162932" in actual
    assert "isotope_error = 4 # documented" in actual and "spectrum_batch_size = 2000" in actual
    assert "variable_mod01 = 15.994915 M" in actual


def test_global_sequence_gates_preserve_charge_mass_offset_and_plex_identity():
    from score_hillis_native_myc import score_winners

    def match(sequence, protein, score, ions=8, calc=1000.0, observed=998.998):
        return {"plain_peptide": sequence, "modified_peptide": "K." + sequence + ".R",
                "protein": protein, "protein_count": "1", "e-value": str(score), "ions_matched": str(ions),
                "charge": "2", "xcorr": "1.9", "calc_neutral_mass": str(calc),
                "exp_neutral_mass": str(observed)}
    hits = {(p, i): match(f"CONTROL{i}{p}", "sp|P01234|OTHER", 0.003)
            for p in "ABCD" for i in range(45)}
    hits.update({("A", 100): match("MYCSEQ", "sp|P01106|MYC_HUMAN", 0.0001),
                 ("B", 100): match("TOOFEW", "sp|P01106|MYC_HUMAN", 0.0001, ions=2),
                 ("C", 100): match("AMBIG", "sp|P01106|MYC_HUMAN,sp|OTHER", 0.0001),
                 ("D", 100): match("MYCSEQ", "sp|P01106|MYC_HUMAN", 0.0001)})
    summary, _ = score_winners(hits)
    passed = [hit for hit in summary["MYC_winners"] if hit["sequence_qualified"]]
    assert [hit["plex"] for hit in passed] == ["A", "D"]
    assert all(row["isotope_offset"] == -1 and abs(row["residual_ppm"]) < 2 for row in passed)
    assert summary["spectrum_winners"] == len(hits) and summary["target_spectrum_winners"] == len(hits)


def test_submitted_ids_link_by_retention_precursor_and_charge_with_ambiguity_excluded():
    from score_hillis_native_myc import link_submitted

    master = [(12.5, 10, 521.0, 2), (13.5, 11, 521.0, 2), (16.5, 12, 521.0, 2),
              (16.505, 13, 521.0, 2)]
    auth = [(12.505, 521.001, 2, "PEPTIDE"), (13.5, 521.0, 3, "NOCHARGE"),
            (16.503, 521.0, 2, "NONUNIQUE")]
    assert link_submitted(auth, master) == {10: {"PEPTLDE"}}


def test_independent_readback_requires_both_file_size_and_full_digest(tmp_path):
    import hashlib
    import json
    import pytest
    from score_hillis_native_myc import verify_source
    raw = tmp_path/"C.raw"
    raw.write_bytes(b"physical acquisition")
    checked = hashlib.sha256(raw.read_bytes()).hexdigest()
    readback = tmp_path/"C.readback.json"
    record = {"sha256":checked,"bytes":raw.stat().st_size,"url":"https://example.org/independent/C.raw"}
    readback.write_text(json.dumps(record))
    assert verify_source(raw,readback)["raw_sha256"]==checked
    readback.write_text(json.dumps(dict(record,bytes=raw.stat().st_size+4)))
    with pytest.raises(ValueError,match="readback"):verify_source(raw,readback)
    readback.write_text(json.dumps(dict(record,sha256="bad")))
    with pytest.raises(ValueError,match="readback"):verify_source(raw,readback)


def test_restore_rejects_short_source_and_keeps_unrelated_file(tmp_path):
    from restore_hillis_native_sources import verified_download
    import hashlib
    import pytest
    from io import BytesIO
    target=tmp_path/"A.raw"
    body=b"unchanged"
    digest=hashlib.sha256(body).hexdigest()
    with pytest.raises(ValueError,match="size or digest"):
        verified_download(target,"mock",digest,len(body),open_url=lambda _:BytesIO(b"short"))
    assert not target.exists()
    verified_download(target,"mock",digest,len(body),open_url=lambda _:BytesIO(body))
    assert target.read_bytes()==body
    with pytest.raises(ValueError,match="Existing"):
        verified_download(target,"mock",hashlib.sha256(b"anything").hexdigest(),len(body),open_url=lambda _:BytesIO(body))
    assert target.read_bytes()==body


def test_hillis_tmt_mass_needs_the_hillis_tag_and_corrected_isotope():
    from score_hillis_search_sensitivity import mass_matches, labeled_mass
    from extract_myc_raw_spectra import PROTON,ISOTOPE
    peptide="ACDEK"
    neutral=labeled_mass(peptide)
    assert abs(neutral-(18.010565+71.037114+103.009185+115.026943+129.042593+128.094963+57.021464+2*229.162932))<1e-8
    assert mass_matches((neutral-ISOTOPE)/2+PROTON,2,neutral)
    assert not mass_matches((neutral+6*ISOTOPE)/2+PROTON,2,neutral)


def test_source_overlap_counts_proteins_per_plex_without_counting_repeat_spectra():
    from score_hillis_search_sensitivity import detect
    records=[("A","P1","LIPID"),("A","P1","LIPID"),("B","P1","ONE"),
             ("A","P2","A"),("A","P2","B"),("C","P2","C"),("C","P2","D"),
             ("D","P3","C")]
    got=detect({"P1","P2","P3"},records)
    assert got=={"reference_proteins":3,"at_least_one_peptide":2,"two_sequences_in_two_plexes":1}


def test_local_mass_comparison_uses_nearest_isotope_and_finite_tail_rank():
    from review_hillis_weak_myc import adjusted_ppm, residual_rank
    hit={"calc_neutral_mass":"1000","exp_neutral_mass":"1001.004354835"}
    assert abs(adjusted_ppm(hit)-1)<.0001
    assert residual_rank(15,[-1,0,1])=={"controls":3,"median_ppm":0,"range_ppm":[-1,1],"two_sided_rank":.25}
    assert residual_rank(1,[])=={"controls":0}


def test_alternative_acetylated_protein_terminus_replaces_its_fixed_tmt_tag():
    from review_hillis_weak_myc import search_parameters
    base="num_output_lines = 1\nnum_enzyme_termini = 2\nvariable_mod03 = 0.0 X\nvariable_mod04 = 0.0 X\n"
    assert "num_output_lines = 10" in search_parameters(base,"primary")
    semi=search_parameters(base,"semi")
    assert "num_enzyme_termini = 1" in semi
    assert "-187.152367 ^" in semi and "0.984016 NQ" in semi


def test_deamidation_shifts_only_ions_that_contain_the_modified_residue():
    from review_hillis_weak_myc import ions, fragments
    native=ions("VIPELNGK")
    modified=ions("VIPELNGK",5)
    assert abs(modified["b6"]-native["b6"]-.984016)<1e-8
    assert modified["b5"]==native["b5"] and modified["y2"]==native["y2"]
    assert abs(modified["y3"]-native["y3"]-.984016)<1e-8
    assert fragments([(native["b5"]+0.0001,90),(100,500)],native,10)["b5"]==90


def test_heldout_expectations_do_not_enter_random_quantification():
    from calibrate_hillis_gapdh_assignment import estimate_q
    calibration=[(.01,False)]*200+[(.1,True)]*5
    estimated=estimate_q(calibration,[.005,.05,.08,1])
    assert estimated[.005]==.005 and estimated[.05]==.005 and estimated[1]==.03
