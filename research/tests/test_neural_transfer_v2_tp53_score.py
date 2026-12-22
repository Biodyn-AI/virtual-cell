import gzip
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_transfer_v2_tp53_score import annotation, read_cpm


def test_annotation_drops_ambiguous_and_duplicate_probes(tmp_path):
    path=tmp_path/'table.gz'
    with gzip.open(path,'wt') as f:
        f.write('ID\tgene_assignment\n1\tx // A // name /// y // A // name\n'
                '2\tx // B // name /// y // C // name\n3\tx // D // name\n4\tx // D // name\n')
    assert annotation(path)=={'1':'A'}


def test_cpm_uses_complete_file_before_common_gene_intersection(tmp_path):
    path=tmp_path/'counts.gz'
    with gzip.open(path,'wt') as f:
        f.write('A\t1\nB\t2\nX\t7\n__no_feature\t90\n')
    normalized,total=read_cpm(path)
    assert total==10 and np.isclose(normalized['A'],np.log2(100001))
