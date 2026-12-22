from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from replay_human_mature_rna_chase import cohorts, subset_curves, summarize


def test_sources_preserve_registered_panel_and_protocol():
    studies=cohorts()
    expected={"E-MTAB-9881":85,"GSE69822":87,"GSE53405":88,"GSE6784":84,"GSE14987":88,"GSE33538":87,"GSE24391":88}
    assert {s:len(row["observed"]) for s,row in studies.items()}==expected
    assert studies["GSE14987"]["paired"] and studies["GSE14987"]["dose"]==pytest.approx(7.8)
    assert sum(row["paired"] for row in studies.values())==1
    assert all("CDH1" not in row["observed"] for row in studies.values())


def test_selects_requested_observation_clock_in_shared_solve():
    assert subset_curves({"G":[0.,.5,1.,2.]},[0,20,30,60],[0,30,60])=={"G":[0.,1.,2.]}
    with pytest.raises(ValueError):
        subset_curves({"G":[0.,.5,1.,2.]},[0,20,30,60],[0,40,60])


def test_paired_replay_scores_only_shared_samples_and_preserves_gene_losses():
    curves={"CCNE2":[0.,.2,-.4],"G":[0.,.2,.2]}
    parent={"CCNE2":[0.,.1,-.1],"G":[0.,.4,.4]}
    candidate={"CCNE2":[0.,.2,-.3],"G":[0.,.4,.4]}
    scores=summarize(curves,parent,candidate,["CCNE2","Unmeasured"])
    assert scores["panels"]["edited"]["candidate"]["mae"]==pytest.approx(.05)
    assert scores["panels"]["persistent_misses"]["parent"]["n"]==1
    assert scores["genes"]["CCNE2"]["gain_vs_parent"]==pytest.approx(.15)
    assert scores["per_minute"]["edited"][1]["candidate"]["mae"]==pytest.approx(.1)


def test_unshrunk_sensitivity_rebuilds_exact_frozen_sbml():
    from hashlib import sha256
    from replay_human_mature_rna_chase import build_arm
    from fit_human_mature_rna_chase import FIT
    from score_flat90_transfer import read_json
    fit=read_json(FIT)
    model=build_arm("unshrunk",fit)
    assert sha256(model.encode()).hexdigest()==fit["models"]["full"]["sbml_sha256"]
