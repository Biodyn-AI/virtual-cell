from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from nuclear_quantifier_sensitivity import sum_rows


class TranscriptAggregationTests(unittest.TestCase):
    def test_sums_transcript_counts_within_gene_before_normalization(self):
        rows=[["T1","1.5","2"], ["T2","2.5","3"],["T3","1","1"]]
        self.assertEqual(sum_rows(rows,{"T1":"A.1","T2":"A.1","T3":"B.8"},2),
                         {"A":[4.,5.],"B":[1.,1.]})

    def test_duplicate_transcripts_fail(self):
        with self.assertRaises(ValueError):
            sum_rows([["T1","1"],["T1","3"]],{"T1":"A.1"},1)
