import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_split_manifest_rejects_internal_duplicates_and_overlap(tmp_path):
    from competitive_arc_reference import read_splits
    for name,lines in (("Training","A\nB"),("Validation","C"),("Test","D")):
        (tmp_path/f"pert_counts_{name}.csv").write_text("target_gene\n"+lines+"\n")
    assert read_splits(tmp_path,(2,1,1))["Test"]==["D"]
    (tmp_path/"pert_counts_Test.csv").write_text("target_gene\nB\n")
    with pytest.raises(ValueError,match="overlap"):read_splits(tmp_path,(2,1,1))


def test_paired_targets_bootstrap_preserves_correlated_errors():
    from competitive_arc_reference import paired_summary
    ours=[dict(target=x,mae=y,correlation=1-y) for x,y in zip("abc",(.1,.2,.3))]
    rival=[dict(target=r["target"],mae=r["mae"]+.3,correlation=r["correlation"]-.2) for r in reversed(ours)]
    summary=paired_summary(ours,rival)
    np.testing.assert_allclose(summary["mae"]["difference_ci"],[-.3,-.3])
    np.testing.assert_allclose(summary["correlation"]["difference_ci"],[.2,.2])


def test_test_and_validation_targets_are_disjoint_in_saved_source():
    import json
    p=Path(__file__).resolve().parents[1]/"results/competitive_pluripotent_split.json"
    if not p.exists():pytest.skip("Pluripotent branch source manifest is separate")
    splits=json.loads(p.read_text())["splits"]
    assert len(set(splits["test"]) & (set(splits["development"]) | set(splits["validation"])))==0


def test_per_cell_log_normalization_is_done_before_group_averaging():
    from competitive_arc_reference_pds import sum_profiles
    from scipy.sparse import csr_matrix
    x=csr_matrix(np.array([[2.,2.,0.],[4.,0.,0.],[1.,1.,2.]],np.float32))
    totals=np.array([4.,4.,4.]);group=np.array([1,1,0])
    result=np.zeros((2,3),float)
    sum_profiles(result,x.data,x.indices,x.indptr,group,totals,4.)
    np.testing.assert_allclose(result[1]/2, (np.log1p([2,2,0])+np.log1p([4,0,0]))/2)


def test_pds_paired_ranks_and_conditional_bootstrap():
    from competitive_arc_reference_pds import compare_ranks
    scores = {"a": 1., "b": .5, "c": .75, "d": .25}
    reference = {k:v-.25 for k,v in reversed(list(scores.items()))}
    paired = compare_ranks(scores, reference)
    assert paired["wins"] == 4
    assert paired["ties"] == 0
    np.testing.assert_allclose(paired["difference_ci95"], [.25,.25])


def test_control_floor_preserves_feasible_expression_changes():
    from competitive_arc_reference_pds import floor_delta
    delta = np.array([[-1., 4., -2.], [2., -2., 0.]])
    floored, count = floor_delta(delta, np.array([.5, 0., 3.]))
    assert count == 2
    np.testing.assert_array_equal(floored, [[-.5, 4., -2.], [2., 0., 0.]])
