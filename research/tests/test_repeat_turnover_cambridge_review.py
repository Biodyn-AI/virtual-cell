import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_cambridge_review import reference_membership


def test_multiple_genes_and_isobar_spellings_are_excluded():
    fasta = ">sp|A|H GN=GENEA PE=1\nAAIAGLIK\n>sp|B|H GN=GENEB PE=1\nAAIAGLIKPPPR\n>sp|C|H GN=GENEC PE=1\nQYEELSSEK\n"
    assert reference_membership({"AALAGLLK", "QYEELSSEK"}, fasta) == {
        "QYEELSSEK": "GENEC"
    }
