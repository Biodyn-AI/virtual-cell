"""Check reference identity, unresolved reads and conditional per-chain costs."""
from io import StringIO
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_mcf10a_panel_isoforms import peptide_index, summarize_library


def test_distinct_transcripts_with_the_same_sequence_and_unresolved_reads():
    fasta = StringIO('>ENSP1|ENST1.1|ENSG1.1|x|x|a|A|2\nMK\n'
                     '>ENSP2|ENST2.1|ENSG1.1|x|x|b|A|2\nMK\n'
                     '>ENSP3|ENST3.1|ENSG1.1|x|x|c|A|4\nMARR\n')
    products = peptide_index(fasta, {'ENSG1'})
    assignments = {t: ('ENSG1', 'protein_coding') for t in products}
    rows = [('ENST1.1', 'Known', 2), ('ENST2.1', 'Known', 1), ('ENST3.1', 'Known', 3),
            ('ENST1.2', 'Known', 1), ('TALON_01', 'ISM', 2)]
    reference = next(iter(products['ENST1.1']))
    record = summarize_library('ENSG1', rows, assignments, products, reference)
    assert record['reads'] == 9 and record['resolved_reads'] == 6
    assert record['resolved_transcripts'] == 3 and record['distinct_sequences'] == 2
    assert record['reference_reads'] == 3 and record['reference_fraction_all'] == pytest.approx(1/3)
    assert record['conditional_cost']['ATP_to_AMP'] == 3 and record['conditional_cost']['GTP_to_GDP'] == 4
    assert record['sequence_length_range'] == [2,4]
    assert sum(record['unresolved'].values()) == 3


def test_gene_mismatch_dual_translation_and_no_detection_are_explicit():
    products = {'t': {'p1': ('other',2)}, 'x': {'p2': ('g',1),'p3': ('g',4)}}
    assignments = {'t': ('g','protein_coding'), 'x': ('g','protein_coding'), 'nc': ('g','lncRNA')}
    rows = [('t','Known',2),('x','Known',4),('nc','Known',3)]
    record = summarize_library('g',rows,assignments,products,None)
    assert record['unresolved'] == {'translation_gene_mismatch':2,'multiple_sequences':4,'lncRNA':3}
    assert record['conditional_cost'] is None
    assert summarize_library('g',[],assignments,products,None)['reference_fraction_all'] is None


def test_declared_protein_length_is_verified():
    with pytest.raises(ValueError):
        peptide_index(StringIO('>p|t|g|x|x|x|x|3\nMA\n'),{'g'})
