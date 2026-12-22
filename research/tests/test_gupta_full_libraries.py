from io import BytesIO
import hashlib
from pathlib import Path
import sys
import unittest
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from quantify_gupta_full_libraries import split_pairs, reference_entries, source_integrity


class WholeLibraryTests(unittest.TestCase):
    def test_every_spot_supplies_one_correctly_named_mate_per_file(self):
        stream = BytesIO(b"@ERR1.1/1\nAT\n+\nII\n@ERR1.1/2\nCT\n+\nII\n"
                         b"@ERR1.2/1\nGT\n+\nII\n@ERR1.2/2\nAC\n+\nII\n")
        left, right = BytesIO(), BytesIO()
        self.assertEqual(split_pairs(stream, (left, right), "ERR1"), 2)
        self.assertIn(b"@ERR1.2/1", left.getvalue())
        self.assertNotIn(b"/2", left.getvalue())
        self.assertIn(b"@ERR1.2/2", right.getvalue())

    def test_rejects_missing_mate_and_incomplete_quality(self):
        for raw in (b"@ERR1.1/1\nAT\n+\nII\n",
                    b"@ERR1.1/1\nAT\n+\nI\n@ERR1.1/2\nCT\n+\nII\n",
                    b"@ERR1.1/1\nAT\n+\nII\n@ERR1.2/2\nCT\n+\nII\n"):
            with self.assertRaises(ValueError):
                split_pairs(BytesIO(raw), (BytesIO(), BytesIO()), "ERR1")

    def test_ensembl_annotation_excludes_alternate_assemblies(self):
        fasta = BytesIO(b">ENST1.1 cdna chromosome:GRCh38:1:3:6:1 gene:ENSG1.1\nAC\nGT\n"
                        b">ENST2.1 cdna chromosome:GRCh38:ALT:3:4:1 gene:ENSG2.1\nAT\n")
        self.assertEqual(list(reference_entries(fasta)), [("ENST1.1", "ENSG1", b"ACGT")])

class SourceIntegrityTests(unittest.TestCase):
    def test_original_object_is_verified_by_multipart_md5(self):
        raw = b"abcdefghijk"
        parts = [raw[i:i+4] for i in range(0,len(raw),4)]
        etag = hashlib.md5(b"".join(hashlib.md5(p).digest() for p in parts)).hexdigest()+"-3"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"ERR1.sra"
            path.write_bytes(raw)
            checked = source_integrity(path, {"etag":etag,"bytes":11}, chunk=4)
            self.assertEqual(checked["sha256"], hashlib.sha256(raw).hexdigest())
            with self.assertRaises(ValueError):
                source_integrity(path, {"etag":"0"*32+"-3","bytes":11},chunk=4)
