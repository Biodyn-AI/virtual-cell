import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_colorado_measure import (
    authorized_early,
    direct_old_fraction,
    integrate,
    q_cutoff,
)


def test_independent_zero_and_cell_site_calibration_recover_mixture():
    base = 0.55
    sites = 8
    weighted = base * (0.4 + 0.6 * (1 - 0.06) ** sites)
    assert direct_old_fraction(weighted, base, sites) == pytest.approx(0.4)
    assert np.isnan(direct_old_fraction(weighted, 0, sites))
    assert np.isnan(direct_old_fraction(weighted, base, 0))
    assert direct_old_fraction(base * 1.1, base, sites) > 1


def test_per_physical_target_decoy_ties_and_no_held_acquisition():
    assert (
        q_cutoff([0.001, 0.002, 0.003, 0.003], [False, False, False, True], 0.4)
        == 0.003
    )
    assert (
        q_cutoff([0.001, 0.002, 0.003, 0.003], [False, False, False, True], 0.2)
        == 0.002
    )
    with pytest.raises(ValueError, match="early"):
        authorized_early(
            [{"state": "normal", "series": 1, "hour": 24, "stage": "held"}],
            "normal",
            1,
            24,
        )


def test_integrates_the_six_isotopes_in_local_time_and_separates_charges():
    mz = 500.0 + np.arange(6) * 1.006276746 / 2
    scans = [
        (t, mz, np.arange(6, dtype=float) + 10) for t in (0.0, 19.0, 20.0, 21.0, 75.0)
    ]
    out, support = integrate(
        np.array([20.0]), np.array([500.0]), np.array([2]), scans, window=2.0
    )
    np.testing.assert_allclose(out[0], (np.arange(6) + 10) * 2)
    assert support.tolist() == [3]


def test_time_specific_fraction_requires_same_peptide_charge_baseline_and_distinct_sequences():
    from repeat_turnover_colorado_measure import paired_peptides

    def specimen(identities, fractions):
        return {
            "gene": np.array(["A"] * len(identities)),
            "sequence": np.array([p for p, z in identities]),
            "charge": np.array([z for p, z in identities]),
            "areas": np.array([[v, 1 - v, 0, 0, 0, 0] for v in fractions]),
            "surveys": np.full(len(identities), 5),
        }

    baseline = specimen([("KK", 2), ("Q", 2)], [0.5, 0.6])
    six = specimen(
        [("Q", 2), ("KK", 3), ("KK", 2), ("M", 2)],
        [0.6, 0.2, 0.5 * (0.4 + 0.6 * 0.94**2), 0.41],
    )
    out = paired_peptides(baseline, six, {"K": 1.0, "Q": 1.0, "M": 1.0})
    assert list(out["sequence"]) == ["Q", "KK"]
    np.testing.assert_allclose(out["old"], [1, 0.4])


def test_gated_late_source_requires_existing_signed_early_gene_roster(tmp_path):
    import pytest
    from repeat_turnover_colorado_source import fetch_stage

    with pytest.raises(FileNotFoundError):
        fetch_stage(tmp_path, "normal", "ihor1", "calibration", tmp_path)
    with pytest.raises(ValueError, match="Unknown"):
        fetch_stage(tmp_path, "normal", "ihor1", "full", tmp_path)


def test_late_search_limits_neutral_masses_before_integration(tmp_path):
    from repeat_turnover_colorado_measure import identifications

    queries = []
    for i, sequence in enumerate(("AAA", "CCC")):
        queries.append(
            f'<spectrum_query assumed_charge="2" retention_time_sec="{30 + i}">'
            f'<search_result><search_hit protein="sp|P{i}|HUMAN" peptide="{sequence}" '
            'calc_neutral_pep_mass="750" num_tot_proteins="1">'
            '<search_score name="expect" value="0.001"/>'
            "</search_hit></search_result></spectrum_query>"
        )
    p = tmp_path / "synthetic.pep.xml"
    p.write_text("<root>" + "".join(queries) + "</root>")
    masses, _ = identifications(p, {"P0": "ACTB", "P1": "MYC"}, {"MYC"})
    assert [(g, s) for _, _, _, g, s in masses] == [("MYC", "CCC")]
    assert not identifications(p, {"P0": "ACTB", "P1": "MYC"}, set())[0]


def test_external_scratch_checks_source_and_publishes_only_finished_conversion(
    tmp_path, monkeypatch
):
    import hashlib
    import subprocess

    from repeat_turnover_colorado_measure import convert_mzml

    raw = tmp_path / "raw" / "example.raw"
    raw.parent.mkdir()
    raw.write_bytes(b"registered raw")
    raw.with_name(raw.name + ".sha256").write_text(
        hashlib.sha256(raw.read_bytes()).hexdigest()
    )
    backup = tmp_path / "backup"
    backup.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = backup / "example.mzML"
    observed = []

    def convert(command, *, check):
        source = Path(next(a[3:] for a in command if a.startswith("-i=")))
        dest = Path(next(a[3:] for a in command if a.startswith("-o=")))
        assert (
            source.parent.parent == scratch and source.read_bytes() == b"registered raw"
        )
        (dest / "example.mzML").write_bytes(b"mzML")
        observed.append(source)

    monkeypatch.setattr(subprocess, "run", convert)
    convert_mzml(raw, out, Path("converter"), scratch=scratch)
    assert (
        out.read_bytes() == b"mzML"
        and len(observed) == 1
        and not list(scratch.iterdir())
    )


def test_paired_spectra_decompress_each_archive_member_once():
    from collections import Counter

    from repeat_turnover_colorado_measure import paired_peptides

    class DiskArchive(dict):
        def __init__(self):
            super().__init__(
                gene=np.array(["A", "B"]),
                sequence=np.array(["AAA", "KKK"]),
                charge=np.array([2, 2]),
                areas=np.array([[0.7, 0.3], [0.6, 0.4]]),
                surveys=np.array([5, 6]),
            )
            self.counts = Counter()

        def __getitem__(self, key):
            self.counts[key] += 1
            return super().__getitem__(key)

    a, b = DiskArchive(), DiskArchive()
    observed = paired_peptides(a, b, {"A": 1, "K": 1})
    np.testing.assert_array_equal(observed["old"], [1, 1])
    assert max(a.counts.values()) == max(b.counts.values()) == 1
