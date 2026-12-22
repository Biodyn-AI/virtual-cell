import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_babraham_dia import identified_psms
from repeat_turnover_raw_silac import K8


def test_native_identifications_require_measured_correct_run_and_both_q_values():
    row = {
        "raw.name": "Human-02_DIA",
        "precursor.sequence": "QAASPEPTIDEK",
        "precursor.charge": 2,
        "precursor.mz.library": 550.0,
        "precursor.rt.observed": 321.0,
        "precursor.decoy": 0,
        "pg.genes": "GENE",
        "pg.qval": 0.009,
        "precursor.qval": 0.008,
    }
    variants = [
        row,
        row | {"pg.genes": "GENE;OTHER"},
        row | {"precursor.qval": 0.02},
        row | {"pg.qval": 0.03},
        row | {"precursor.decoy": 1},
    ]
    assert identified_psms(
        pd.DataFrame(variants), "Human-02_DIA", {"GENE", "OTHER"}
    ) == [(2, 550.0, 550.0 + K8 / 2, 321.0, "GENE", "QAASPEPTIDEK")]
    with pytest.raises(ValueError):
        identified_psms(
            pd.DataFrame([row | {"raw.name": "Human-03_DIA"}]), "Human-02_DIA", {"GENE"}
        )


def test_reference_sequence_lookup_rejects_shared_backbones_and_keeps_mature_n_terminus(
    tmp_path,
):
    from repeat_turnover_babraham_dia import unique_backbones

    fasta = tmp_path / "reviewed.fasta"
    fasta.write_text(
        ">sp|A|A_HUMAN Example GN=ALPHA\nMANTERPEPVKLYSINK\n>sp|B|B_HUMAN Example GN=BETA\nMNSKLYSINK\n"
    )
    # Proline blocks tryptic cleavage after the preceding arginine.
    rows = [
        (2, 500.0, 504.0, 120.0, "ALPHA", s)
        for s in ("ANTERPEPVK", "LYSINK", "MANTERPEPVKLYSINK")
    ]
    assert [r[-1] for r in unique_backbones(rows, fasta)] == [
        "ANTERPEPVK",
        "MANTERPEPVKLYSINK",
    ]


def test_isobaric_or_embedded_second_gene_prevents_a_unique_protein_call(tmp_path):
    from repeat_turnover_babraham_dia import unique_backbones

    fasta = tmp_path / "isobars.fasta"
    fasta.write_text(
        ">a GN=ALPHA\nMANTERPEPVKLYSINK\n"
        ">b GN=BETA\nMANTERPEPVKAPEPSTIDEK\n"
        ">c GN=GAMMA\nMANTERPEPVKAAPEPSTLDEKY\n"
    )
    # The second protein has the same mass-indistinguishable sequence embedded
    # inside a longer peptide, so master protein inference cannot resolve it.
    rows = [(2, 500.0, 504.0, 120.0, "BETA", "APEPSTIDEK")]
    assert unique_backbones(rows, fasta) == []


def test_original_uniprot_entry_name_maps_to_its_searched_gene_symbol(tmp_path):
    from repeat_turnover_babraham_dia import fasta_labels

    fasta = tmp_path / "searched.fasta"
    fasta.write_text(
        ">sp|Q05397|FAK1_HUMAN Example GN=PTK2 PE=1\nACDEK\n"
        ">sp|Q0|NEW_HUMAN No gene assigned\nACDEF\n"
    )
    labels = fasta_labels(fasta)
    assert labels["FAK1_HUMAN"] == labels["PTK2"] == "PTK2"
    assert "NEW_HUMAN" not in labels
    assert "FAK1_HUMAN;NEW_HUMAN" not in labels
