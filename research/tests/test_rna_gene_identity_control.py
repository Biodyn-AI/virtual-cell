from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_gene_permutation_keeps_trajectory_and_studies_equally_weighted():
    from review_rna_gene_identity_control import identity_metrics
    observed = [np.array([[.2, -.4], [.2, -.4]]), np.array([[1., -.5]])]
    correct = identity_metrics(observed, observed, np.array([[0, 1], [1, 0]]))
    assert correct["error"][0] == 0.
    assert np.allclose(correct["error"][1], 1.05)
    assert correct["replicated"].tolist() == [2, 0]


def test_complete_cases_requires_each_gene_in_every_clock():
    from review_rna_gene_identity_control import common_genes
    studies = {"one":[{"A":(1,2), "B":(0,1)}], "two":[{"A":(4,5)}, {"A":(-1,1),"C":(2,1)}]}
    assert common_genes(studies, {"A","B","C"}) == ["A"]
