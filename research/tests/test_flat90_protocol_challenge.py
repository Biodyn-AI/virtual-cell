import gzip
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from score_flat90_protocol_challenge import observed_curves, read_signals, select_probes


class ProtocolChallengeTests(unittest.TestCase):
    def test_matrix_columns_follow_registered_samples_and_reject_wrong_identity(self):
        study = dict(all_sample_titles={"C": "untreated", "X": "excluded", "T": "EGF"},
                     samples=[["C"], ["T"]], platform="GPL")
        lines = ["!Sample_geo_accession\tC\tX\tT", "!Sample_title\tuntreated\texcluded\tEGF",
                 "!Sample_platform_id\tGPL\tGPL\tGPL", "!series_matrix_table_begin",
                 "ID_REF\tC\tX\tT", "p\t2.0\tnonnumeric-in-excluded-arm\t4.0", "!series_matrix_table_end"]
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "fixture.gz"
            path.write_bytes(gzip.compress("\n".join(lines).encode()))
            self.assertEqual(read_signals(path, study, {"p"}), {"p": [2., 4.]})
            study["all_sample_titles"]["T"] = "unexpected change"
            with self.assertRaises(ValueError):
                read_signals(path, study, {"p"})

    def test_scale_and_complete_probe_eligibility(self):
        probes = {"G": ["a", "b", "missing"], "H": []}
        columns = [[0, 1], [2, 3]]
        observed, used = observed_curves(probes, {"a": [1, 3, 4, 4], "b": [0, 2, 1, 1]},
                                         columns, "linear")
        self.assertEqual(observed, {"G": [0., 1.], "H": [None, None]})
        self.assertEqual(used["G"], ["a"])
        observed, _ = observed_curves(probes, {"a": [-2, 0, 1, 1]}, columns, "log2")
        self.assertEqual(observed["G"], [0., 2.])

    def test_probe_assignment_uses_symbol_and_entrez_and_registered_tier(self):
        rows = [dict(ID=p, **{"Gene symbol": sym, "Gene ID": eid}) for p, sym, eid in
                [("1_s_at", "OLD", "5"), ("2_at", "G", "5"), ("3_at", "G///Q", "5///7"),
                 ("4_at", "G", "7"), ("5_x_at", "G", "5"), ("6", "OLD", "5")]]
        identity = {"G": {"entrez_id": "5", "accepted_symbols": ["G", "OLD"]}}
        self.assertEqual(select_probes(rows, identity, "GPL570"), {"G": ["2_at"]})
        self.assertEqual(select_probes(rows, identity, "GPL6244"), {"G": ["6"]})
