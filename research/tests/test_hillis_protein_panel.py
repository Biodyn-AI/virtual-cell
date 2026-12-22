from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_copy_balance_rejects_shared_sources_and_unaccounted_form_exchanges():
    from forecast_hillis_protein_panel import owner
    birth={"p":(1,"X",False),"q":(1,"Y",False)}
    assert owner({"p":1,"sink":-1},birth,{"sink"})=="X"
    assert owner({"p":1,"q":1},birth,set()) is None
    assert owner({"p":1,"binding":-1},birth,set()) is None
    assert owner({"p":.5},birth,set()) is None


def test_panel_uses_ratios_of_summed_reporters_then_equal_peptides_and_two_plexes():
    from score_hillis_protein_panel import summarize
    def row(plex,seq,treated,mock,protein="P123",gene="X"):
        return dict(plex=plex,sequence=seq,modified="K."+seq+".R",treated=treated,mock=mock,accession=protein,gene=gene)
    records=[row("A","ONE",2,1),row("A","ONE",8,4),row("A","TWO",4,4),
             row("B","ONE",1,1),row("B","THREE",1,1),row("C","ONE",9,1),
             row("A","OX",9,1),row("A","MISS",0,2)]
    records[-2]["modified"]="K.O[16]X.R"
    output=summarize(records,{"X"})
    assert output['panels']["X"]["A"]["peptide_folds"]=={"ONE":2.0,"TWO":1.0}
    assert set(output['eligible']["X"]["plexes"])=={"A","B"}
    assert abs(output['eligible']["X"]["log2_fold"]-0.29248125036)<1e-9
    assert not output['eligible']["X"]["loading_corrected_plexes"]


def test_shared_accessions_and_modified_spectra_do_not_count_as_multiple_sequences():
    from score_hillis_protein_panel import summarize
    rows=[dict(plex=p,sequence="PEPTIDE",modified="R.PEPTIDE.R",treated=3,mock=2,accession="P1",gene="X")
          for p in "ABC"]
    rows.extend(dict(r,sequence="PEPTLDE",modified="R.PEPTLDE.R") for r in list(rows))
    assert not summarize(rows,{"X"})["eligible"]


def test_sensitivity_drops_a_sequence_across_plexes_before_rechecking_coverage():
    from review_hillis_panel_robustness import omissions
    panels={"A":{"SEQ1":2,"SEQ2":2,"SEQ3":2},"B":{"SEQ1":4,"SEQ2":4},
            "C":{"SEQ2":8,"SEQ3":8}}
    original,spectra,plexes=omissions(panels,{"A":2,"B":2,"C":2})
    assert original==1
    assert set(spectra)=={"SEQ1","SEQ3"} and spectra["SEQ1"]==1 and spectra["SEQ3"]==.5
    assert plexes=={"A":1.5,"B":1.0,"C":.5}
    _,short_sequences,short_plexes=omissions({"A":panels["B"],"B":panels["B"]},{"A":1,"B":1})
    assert not short_sequences and not short_plexes


def test_channel_reviewer_catches_swapped_denominator_and_duplicate_raw_scans():
    import pytest
    from review_hillis_panel_robustness import validate_reporters
    labels={"A":{"24h EGF":"127C","DMSO":"126"}}
    row=dict(plex="A",scan=14,channels={"126":10,"127C":0},treated=0,mock=10)
    assert validate_reporters([row],labels)=={"A":1}
    with pytest.raises(ValueError,match="reporter"):
        validate_reporters([dict(row,mock=0)],labels)
    with pytest.raises(ValueError,match="Duplicate"):
        validate_reporters([row,row],labels)
