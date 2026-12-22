import sqlite3

import numpy as np
from repeat_turnover_padova_measure import precursor_fraction, quantify


def test_measured_charge_and_number_of_lysines_determine_isotope_orientation():
    rows = [(2, 504.013419, 3, 10.0), (1, 500.0, 3, 30.0)]
    assert precursor_fraction("KPEPTK", rows) == (0.75, 30, 10)
    assert precursor_fraction("PEPTK", rows) is None
    assert precursor_fraction("KPEPTK", rows[:1]) is None
    assert precursor_fraction("KPEPTK", [rows[0], rows[0], rows[1]]) is None
    assert precursor_fraction("KPEPTK", [(2, rows[0][1], 3, 0), rows[1]]) is None


def test_quantification_respects_gene_scope_and_deduplicates_charge_and_spectrum():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE ProteinAnnotations(ProteinID INTEGER, Description TEXT);
        CREATE TABLE Peptides(PeptideID INTEGER, ProcessingNodeNumber INTEGER, SpectrumID INTEGER,
                              ConfidenceLevel INTEGER, SearchEngineRank INTEGER, Sequence TEXT);
        CREATE TABLE PeptidesProteins(PeptideID INTEGER, ProcessingNodeNumber INTEGER, ProteinID INTEGER);
        CREATE TABLE PrecursorIonQuanResultsSearchSpectra(QuanResultID INTEGER, SearchSpectrumID INTEGER);
        CREATE TABLE PrecursorIonQuanResults(QuanResultID INTEGER, QuanChannelID INTEGER,
                            Mass REAL, Charge INTEGER, Area REAL);
    """)
    db.executemany(
        "INSERT INTO ProteinAnnotations VALUES (?,?)",
        [(1, ">sp|P1|HUMAN GN=A"), (2, ">sp|P2|HUMAN GN=B")],
    )
    for i, sequence, protein, q in [
        (1, "PEPTK", 1, 1),
        (2, "PEPTK", 1, 1),
        (3, "ALTK", 1, 2),
        (4, "LEAK", 2, 3),
        (5, "MIXK", 1, 4),
        (6, "MIXK", 2, 4),
    ]:
        db.execute("INSERT INTO Peptides VALUES (?,2,?,3,1,?)", (i, i, sequence))
        db.execute("INSERT INTO PeptidesProteins VALUES (?,2,?)", (i, protein))
        db.execute(
            "INSERT INTO PrecursorIonQuanResultsSearchSpectra VALUES (?,?)", (q, i)
        )
    for q in (1, 2, 3, 4):
        db.executemany(
            "INSERT INTO PrecursorIonQuanResults VALUES (?,?,?,?,?)",
            [(q, 1, 500, 2, 30 * q), (q, 2, 503.010065, 2, 10 * q)],
        )
    rows = quantify(db, {"P1": "A", "P2": "B"}, {"A"})
    assert rows["gene"].tolist() == ["A", "A"]
    assert rows["sequence"].tolist() == ["ALTK", "PEPTK"]
    np.testing.assert_equal(rows["old"], [0.75, 0.75])
    assert rows["quantifications"].tolist() == [1, 1]


def test_unknown_or_unfrozen_native_stage_cannot_start_remote_download(tmp_path):
    import pytest
    from repeat_turnover_padova_stage import stage

    with pytest.raises(ValueError, match="Unknown"):
        stage(tmp_path, tmp_path, "unmasked", tmp_path, None, workers=1)
    with pytest.raises(FileNotFoundError):
        stage(tmp_path, tmp_path, "calibration", tmp_path, None, workers=1)


def test_old_mascot_db_uses_unique_highest_score_before_confidence_filter():
    from repeat_turnover_padova_measure import ranked_peptides

    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE Peptides(PeptideID INTEGER, ProcessingNodeNumber INTEGER, SpectrumID INTEGER, ConfidenceLevel INTEGER, Sequence TEXT);
        CREATE TABLE ProcessingNodeScores(ProcessingNodeID INTEGER, ScoreID INTEGER, ScoreName TEXT, IsMainScore INTEGER);
        CREATE TABLE PeptideScores(ProcessingNodeNumber INTEGER, PeptideID INTEGER, ScoreID INTEGER, ProcessingNodeID INTEGER, ScoreValue REAL);
        INSERT INTO ProcessingNodeScores VALUES (30,13,'IonScore',1);
        INSERT INTO Peptides VALUES (1,2,80,3,'ONE'),(2,2,80,2,'TWO'),(3,2,81,3,'A'),(4,2,81,3,'B'),(5,2,82,3,'LOW'),(6,2,82,1,'TOP');
        INSERT INTO PeptideScores VALUES (2,1,13,30,80),(2,2,13,30,20),(2,3,13,30,50),(2,4,13,30,50),(2,5,13,30,20),(2,6,13,30,90);
    """)
    assert [r[:2] for r in db.execute(ranked_peptides(db))] == [(1, 2)]


def test_interrupted_remote_header_uses_fresh_direct_deposit_check(
    tmp_path, monkeypatch
):
    from repeat_turnover_padova_stage import acquire

    calls = []

    def fetch(item, *, transport, via=None):
        calls.append((item, transport, via))
        if via:
            raise ValueError("Incomplete header")

    monkeypatch.setattr("repeat_turnover_padova_stage.fetch", fetch)
    dest = tmp_path / "cell42.msf"
    acquire(dest, {"ftp": "ftp://example.invalid/protein.msf", "bytes": 42}, "ihor1")
    assert [c[2] for c in calls] == ["ihor1", None]
