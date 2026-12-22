import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_6to7_remote import independent_peptides, permitted_psms


def test_private_identities_are_stripped_before_remote_peptide_matching():
    psms = [
        (2, 500.0, 504.0, 4.0, "Anchor", "a"),
        (2, 500.0, 504.0, 4.0, "Held", "secret"),
        (2, 700.0, 704.0, 25.0, "Anchor", "b"),
    ]
    permitted = permitted_psms(psms, {"Anchor"})
    assert all("Held" not in p and "secret" not in p for p in permitted)
    peaks = [(2, 500.0, 504.0, 4.0, 100, 100), (2, 700.0, 704.0, 25.0, 10, 30)]
    assert independent_peptides(permitted, peaks, False) == [["Anchor", "b", 0.25]]
    assert independent_peptides(permitted, peaks, True) == [["Anchor", "b", 0.75]]


def test_held_remote_replay_checks_joint_release_before_any_assay_read(
    tmp_path, monkeypatch
):
    import pytest
    import repeat_turnover_6to7_remote as replay

    def no_source(*args):
        raise AssertionError("The assay was accessed without its forecast seal")

    monkeypatch.setattr(replay, "physical_sources", no_source)
    with pytest.raises(FileNotFoundError):
        replay.run(tmp_path, "bcell", "ihor1", 1, 1, stage="truth")
