"""Study 858. All numeric test inputs are synthetic."""
from dataclasses import replace
from fractions import Fraction
from io import BytesIO
from math import lcm
import numpy as np
import pytest

from scripts import systems_egf_rank_folds as f


SPEC = dict(series="GSE9", platform="GPL1", samples=["GSM1", "GSM2"], titles=["UT", "EGF"], controls=1)
TEXT = (b'!Series_geo_accession\t"GSE9"\n!Sample_title\tEGF\tother\tUT\n'
        b'!Sample_platform_id\tGPL1\tGPL1\tGPL1\n!Sample_geo_accession\tGSM2\tGSM3\tGSM1\n'
        b'!series_matrix_table_begin\n"ID_REF"\t"GSM2"\t"GSM3"\t"GSM1"\n'
        b'"a"\t-3.5\tignored\t0\n"unused"\tNA\tNA\tNA\n"b"\t1e-2\tbad\t-5\n'
        b'!series_matrix_table_end\n')
MAP = {"a": 7, "b": 3}


def test_select_authorized_arrays_and_probes():
    genes, values = f.signals(BytesIO(TEXT), SPEC, MAP)
    np.testing.assert_array_equal(genes, [7, 3])
    np.testing.assert_array_equal(values, [[0, -3.5], [-5, .01]])


@pytest.mark.parametrize("old,new", [
    (b"GSE9", b"GSE8"), (b"GSM1", b"GSM2"), (b"\tEGF\t", b"\tUT\t"),
    (b"!Sample_title", b"!Sample_other"), (b"GPL1", b"GPL2"), (b'"GSM2"', b'"GSM1"'),
    (b'"a"', b'"b"'), (b'"a"', b'"unknown"'), (b"1e-2", b"NA"), (b"1e-2", b"1e8888"),
    (b"-3.5", b"inf"), (b"\tignored", b""), (b"!series_matrix_table_end", b""),
    (b"!series_matrix_table_end", b"!series_matrix_table_end\nmore")])
def test_bad_structure_or_invalid_required_values(old, new):
    with pytest.raises(ValueError):
        f.signals(BytesIO(TEXT.replace(old, new)), SPEC, MAP)


def test_wolfer_checks_protocol_and_processing():
    source = TEXT.replace(b"GSE9", b"GSE14987")
    protocol = (b"!Sample_treatment_protocol_ch1" + b"\t50 ng/ml for 2 hours" * 3 +
                b"\n!Sample_data_processing" + b"\tMAS5" * 3 + b"\n")
    spec = dict(SPEC, series="GSE14987")
    f.signals(BytesIO(protocol + source), spec, MAP)
    for old in (b"50 ng/ml", b"MAS5"):
        with pytest.raises(ValueError):
            f.signals(BytesIO(protocol.replace(old, b"wrong") + source), spec, MAP)


def naive(x, genes, mask, value):
    by_gene = [x[genes == i] for i in np.unique(genes[mask])]
    mass = sum(Fraction(int(2 * (v < value).sum() + (v == value).sum()), 2 * len(v)) for v in by_gene)
    return float(mass / len(by_gene))


@pytest.mark.parametrize("multiplicities", [[2, 1, 3, 1], [41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89]])
def test_fractional_weights_when_denominator_exceeds_machine_range(multiplicities):
    counts = multiplicities + [3]
    genes = np.repeat(np.arange(len(counts)), counts)
    mask = genes != genes[-1]
    x = (np.arange(len(genes)) % 9).astype(float)
    x[-3:] = [-3, 4, 19]
    expected = {value: naive(x, genes, mask, value) for value in np.unique(x)}
    got = f.percentiles(x, genes, mask)
    np.testing.assert_array_equal(got, [expected[value] for value in x])
    if len(counts) > 10:
        assert lcm(*multiplicities) > 2**63
    else:
        np.testing.assert_array_equal(got, f.assay.percentiles(x, genes, mask))


def fake(ncontrol=2, treated=1):
    genes = np.array([3, 5, 6, 8, 11, 12, 14, 17], dtype=np.int64)
    probes = np.repeat(genes, [1, 2, 4, 2, 3, 1, 2, 5])
    values = np.random.default_rng(858).integers(-3, 4, size=(len(probes), ncontrol + treated))
    chrom = np.array(["Y", "1", "2", "3", "4", "5", "6", "X"])
    return f.Panel(genes, chrom, probes, values.astype(float), ncontrol)


def test_arm_means_after_gene_medians():
    a = fake()
    included = np.isin(a.probes, a.genes[4:])
    actual = f.contrast(a, a.genes[4:])
    expected = []
    for gene in a.genes:
        row = [np.median([naive(x, a.probes, included, v) for v in x[a.probes == gene]]) for x in a.values.T]
        expected.append(row[2] - (row[0] + row[1]) / 2)
    np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)


def test_exclusions_change_reference_without_cross_contamination():
    panel = fake()
    _, _, groups = f.partition(panel, "01")
    shifted = panel.values.copy()
    shifted[np.isin(panel.probes, panel.genes[groups == 0])] = [900, 900, -800]
    changed = replace(panel, values=shifted)
    for key in ("0", "01", "02", "03"):
        original, truth, _ = f.partition(panel, key)
        after, revised, _ = f.partition(changed, key)
        np.testing.assert_array_equal(original["y"], after["y"])
        if len(key) == 2:
            inner = panel.genes[groups == int(key[1])]
            mask = np.isin(truth["test"], inner)
            np.testing.assert_array_equal(truth["y"][mask], revised["y"][mask])
    outer = f.partition(panel, "0")[0]
    nested = f.partition(panel, "01")[0]
    assert not np.array_equal(nested["y"], outer["y"][np.isin(outer["train"], nested["train"])])


@pytest.mark.parametrize("key", ["00", "31", "021", "4", "", "2x"])
def test_keys(key):
    with pytest.raises(ValueError):
        f.partition(fake(), key)


def test_full_issuance_and_inner_truth_isolation(tmp_path):
    pair = {name: fake() for name in f.SERIES}
    dest = tmp_path / "issued"
    report = f.write(dest, pair, {"synthetic": True})
    assert len(report["visible"]) == len(report["truth"]) == 30
    assert len(report["calibration"]) == 36
    for series, a in pair.items():
        for outer in range(4):
            for inner in range(4):
                if outer == inner:
                    continue
                code = "".join(sorted(str(outer) + str(inner)))
                name = f"{series}/fold{code}.npz"
                cal = f"{series}/fold{outer}_{inner}.npz"
                with np.load(dest / "visible" / name) as v, np.load(dest / "truth" / name) as t, \
                        np.load(dest / "calibration" / cal) as c:
                    assert set(v.files) == {"train", "test", "y"}
                    assert set(t.files) == set(c.files) == {"test", "y"}
                    np.testing.assert_array_equal(v["test"], t["test"])
                    np.testing.assert_array_equal(c["test"], a.genes[np.array([inner, inner + 4])])
                    np.testing.assert_array_equal(c["y"], t["y"][np.isin(t["test"], c["test"])])
                    assert report["calibration"][cal] == f.assay.digest(dest / "calibration" / cal)
    f.verify(dest, report, pair)
    with pytest.raises(FileExistsError):
        f.write(dest, pair, {"synthetic": True})
    corrupt = dest / "calibration/GSE14987/fold0_1.npz"
    corrupt.write_bytes(b"bad")
    with pytest.raises(ValueError):
        f.verify(dest, report, pair)


@pytest.mark.parametrize("role,filename", [("truth", "fold03"), ("visible", "fold0"), ("calibration", "fold3_0")])
def test_digest_alone_cannot_validate_changed_labels(tmp_path, role, filename):
    panels = {name: fake() for name in f.SERIES}
    dest = tmp_path / "issued"
    report = f.write(dest, panels, {"synthetic": True})
    name = f"GSE33538/{filename}.npz"
    path = dest / role / name
    with np.load(path) as stored:
        packet = dict(stored)
    packet["y"][0] += .2
    np.savez(path, **packet)
    report[role][name] = f.assay.digest(path)
    with pytest.raises(ValueError):
        f.verify(dest, report, panels)


def test_histogram_reconstruction_checks_ties_without_integer_shortcut():
    a = fake(3, 3)
    train = a.genes[2:6]
    np.testing.assert_allclose(f.reconstruct(a, train), f.contrast(a, train), atol=1e-14, rtol=0)
