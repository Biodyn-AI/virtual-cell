import io
import pathlib
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from score_flat90_pol2 import CHROMS, cut_mask, library, relative_window, region_curve
from audit_flat90_pol2 import author_canonical_total


class PolymeraseTests(unittest.TestCase):
    def test_author_metadata_total_excludes_mitochondrial_and_unplaced_tags(self):
        text = "genome\t10\t17\nchr1\t4\t5\nchrX\t2\t3\nchrM\t1\t8\nchrUn_gl0\t1\t1\n"
        self.assertEqual(author_canonical_total(text), (8., 17.))

    def test_weighted_tags_use_first_and_last_one_based_positions_on_both_strands(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "tags.tar.gz"
            with tarfile.open(path, "w:gz") as stream:
                for chrom in CHROMS:
                    payload = f"\t{chrom}\t1\t0\t1.5\t25\n\t{chrom}\t2\t1\t2\t25\n".encode()
                    member = tarfile.TarInfo(f"tag/{chrom}.tags.tsv")
                    member.size = len(payload)
                    stream.addfile(member, io.BytesIO(payload))
            windows = {"G": {"chrom": "chr1", "intervals": {"promoter": [[0, 1]], "early_body": [[1, 2]]}}}
            counts, bins, total = library(path, windows)
            self.assertEqual(counts["G"], {"promoter": 1.5, "early_body": 2.})
            self.assertEqual(bins["chr1", 0], 3.5)
            self.assertEqual(total, len(CHROMS)*3.5)

    def test_windows_are_strand_aware_half_open_with_neighbor_masking(self):
        self.assertEqual(relative_window(100, 20100, "+", 2000, 10000), (2100, 10100))
        self.assertEqual(relative_window(100, 20100, "-", 2000, 10000), (10100, 18100))
        self.assertEqual(cut_mask((10, 50), [(5, 20), (18, 22), (29, 35), (49, 90)]),
                         [(22, 29), (35, 49)])

    def test_group_mean_uses_library_denominators_and_fixed_detection_set(self):
        counts = [10, 20, 20, 40, 40, 80]
        scales = [1, 2, 1, 2, 1, 2]
        self.assertEqual(region_curve(counts, scales, 10), [0., 1., 2.])
        self.assertEqual(region_curve(counts, scales, 11, omit=0), [None] * 3)
