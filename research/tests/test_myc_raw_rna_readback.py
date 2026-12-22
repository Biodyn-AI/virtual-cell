from io import StringIO
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from quantify_myc_sra_subsamples import held_transcripts


def test_all_myc_transcripts_and_gene_labels_must_agree():
    stream='target_id\tlength\teff_length\test_counts\ttpm\n'
    row='tx.1|gene.1|x|y|name|MYC|5\t5\t3\t24\t5.5\n'
    assert held_transcripts(StringIO(stream+row),{'tx.1'},'gene.1')['MYC_estimated_fragments']=={'tx.1':24.}
    with pytest.raises(ValueError):
        held_transcripts(StringIO(stream+row+row),{'tx.1'},'gene.1')
    with pytest.raises(ValueError):
        held_transcripts(StringIO(stream+row.replace('MYC','other')),{'tx.1'},'gene.1')
