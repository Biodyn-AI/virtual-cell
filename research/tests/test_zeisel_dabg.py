from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from zeisel_dabg import background_design, bh_limit, endpoint_evidence


class DetectionEvidenceTests(unittest.TestCase):
    def test_keeps_only_antigenomic_design_controls(self):
        source=StringIO("#%chip_type=HuEx-1_0-st-v2\n#%lib_set_name=HuEx\n#%lib_set_version=r2\n"
                        "8\tcontrol->bgp->genomic\n\t1\n\t\t10\tpm:st\t5\t25\t13\tAAAAA\n"
                        "9\tcontrol->bgp->antigenomic\n\t2\n\t\t11\tpm:st\t8\t25\t13\tACTGA\n")
        dest=StringIO()
        self.assertEqual(background_design(source,dest),(1,1))
        self.assertIn("11\t9\t8",dest.getvalue())
        self.assertNotIn("10\t8\t5",dest.getvalue())

    def test_bh_uses_all_probes_in_the_defined_universe(self):
        self.assertEqual(bh_limit([.001,.02,.11,.8]),.02)
        self.assertIsNone(bh_limit([.3,.7]))

    def test_requires_detection_in_all_three_repeats_at_baseline_and_endpoint(self):
        ids=list("abcde")
        values={p:[10,10,10,20,20,20] for p in ids}
        probabilities={p:[.01]*6 for p in ids}
        probabilities["e"][0]=.03
        evidence=endpoint_evidence(ids,values,probabilities,[.02]*6,[0,20])
        self.assertEqual(evidence["n_probes"],[4,4])
        self.assertEqual(evidence["median_log2"],[0,1])
        probabilities["a"][3]=.03
        self.assertIsNone(endpoint_evidence(ids,values,probabilities,[.02]*6,[0,20])["median_log2"][1])


class DetectionArchiveTests(unittest.TestCase):
    def test_verifies_native_probability_table_and_its_original_cel(self):
        import gzip
        import hashlib
        from io import BytesIO
        import tarfile
        import tempfile
        from zeisel_dabg import verify_sample_sources

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            cel = gzip.compress(b"sample CEL")
            table = b"probeset_id\tsample.CEL\n123\t0.01234\n"
            with tarfile.open(work / "GSE24391_RAW.tar", "w") as archive:
                info = tarfile.TarInfo("sample.CEL.gz")
                info.size = len(cel)
                archive.addfile(info, BytesIO(cel))
            (work / "native-tables").mkdir()
            path = work / "native-tables/sample.summary.txt.gz"
            path.write_bytes(gzip.compress(table))
            rows = [dict(cel_gzip_sha256=hashlib.sha256(cel).hexdigest(),
                         vendor_table_sha256=hashlib.sha256(table).hexdigest())]
            verify_sample_sources(work, ["sample"], rows)
            path.write_bytes(gzip.compress(table + b"extra\n"))
            with self.assertRaisesRegex(ValueError, "sample"):
                verify_sample_sources(work, ["sample"], rows)
