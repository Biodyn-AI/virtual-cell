import csv
import gzip
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_carrera_gene_matrix import save_gene_matrix


class CarreraExportTests(unittest.TestCase):
    def test_export_preserves_sample_order_and_exact_double_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "genes.tsv.gz"
            original = {"gene2": [12.7, 0.0], "gene1": [0.33333333333333331, 130.49999999999926]}
            save_gene_matrix(path, ["runB", "runA"], original)
            with gzip.open(path, "rt") as stream:
                rows = list(csv.reader(stream, delimiter="\t"))
            self.assertEqual(rows[0], ["ensembl_gene_id", "runB", "runA"])
            self.assertEqual([row[0] for row in rows[1:]], ["gene1", "gene2"])
            self.assertEqual({row[0]: list(map(float, row[1:])) for row in rows[1:]}, original)

    def test_fails_before_publication_if_a_sample_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "partial.tsv.gz"
            with self.assertRaises(ValueError):
                save_gene_matrix(path, ["run1", "run2"], {"gene1": [4]})
            self.assertFalse(path.exists())
