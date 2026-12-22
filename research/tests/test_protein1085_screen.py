from scripts import protein1085_screen as m


def test_reagent_aliases_are_exact_and_keep_missing_distinct():
    assert m.present(['CD8a','CD19','CD123','CD3D','CD45RO','CD279_TotalSeqC'])==['CD279','CD8','CD19']
    assert m.present([])==[]


def test_duplicate_arms_do_not_count_as_labs():
    rows={'GSE1':{'samples':[{'accession':'GSM1'},{'accession':'GSM2'}]},
          'GSE2':{'samples':[{'accession':'GSM1'}]},
          'GSE3':{'samples':[{'accession':'GSM3'}]}}
    assert m.overlap(rows)=={'GSE1':{'GSE2':1},'GSE2':{'GSE1':1},'GSE3':{}}


def test_copenhagen_omits_followup_and_culture():
    t=['L-CTCL Patient 01, first timepoint, PBMCs ex vivo',
       'L-CTCL Patient 01, second timepoint +7 days, PBMCs ex vivo',
       'L-CTCL Patient 02, second timepoint +7 days, PBMCs ex vivo',
       'L-CTCL Patient 03, PBMCs, cultured as PBS control for 24 hours',
       'L-CTCL Patient 04, PBMCs ex vivo']
    assert m.first_blood(t)==['01','04']


def test_copenhagen_uses_conjugates_only():
    rows = ['TotalSeq(TM)-C0080 anti-human CD8a','anti-human CD3','TotalSeq(TM)-C0081 anti-human CD14',
            'TotalSeq(TM)-C0051 anti-human CD14','TotalSeq(TM)-C0063 anti-human CD45RA']
    assert m.conjugates(rows)==['CD8a','CD14','CD14','CD45RA']
