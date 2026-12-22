"""Joining disjoint promoter edits must preserve every earlier mixed-profile reaction."""
from pathlib import Path
import sys

import libsbml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from fit_erk_rna_response import background
from vhcell.e2f_cycle_promoters import TARGETS, apply_cycle_gain
from vhcell.rna_regulation_profiles import build_research_profile


def test_mixed_parent_preserves_its_reaction_laws_except_the_four_registered_targets():
    parent,_=build_research_profile(background(),"mixed",ROOT/"results")
    source=libsbml.readSBMLFromString(parent)
    joint=libsbml.readSBMLFromString(apply_cycle_gain(parent,16))
    before,after=source.getModel(),joint.getModel()
    changed={r.getId() for r in before.getListOfReactions() if
             libsbml.formulaToL3String(r.getKineticLaw().getMath()) !=
             libsbml.formulaToL3String(after.getReaction(r.getId()).getKineticLaw().getMath())}
    assert changed==set(TARGETS.values())
    assert after.getNumSpecies()==before.getNumSpecies()+1
    assert after.getNumReactions()==before.getNumReactions()+2


def test_normal_simulator_exports_frozen_joint_model_and_reports_all_regulated_genes(tmp_path,monkeypatch):
    import hashlib
    import json
    import simulate_dusp6_feedback as cli
    from vhcell.broad_rna_promoters import PANEL
    expected="91e4c1355e375cf32eeb2c0cf6a5709e7e97efc39d422fdeccf6a4ab03bf4fe8"
    xml=tmp_path/"joint.xml"
    monkeypatch.setattr(sys,"argv",["simulate_mcf10a.py","--rna-regulation","mixed-cycle","--export-sbml",str(xml)])
    cli.main(select_egf_profile=True)
    assert hashlib.sha256(xml.read_bytes()).hexdigest()==expected
    dest=tmp_path/"joint.json"
    monkeypatch.setattr(sys,"argv",["simulate_mcf10a.py","--rna-regulation","mixed-cycle","--output",str(dest)])
    monkeypatch.setattr(cli,"run",lambda *args,**options: {"genes":options["requested_rna"].split(",")})
    cli.main(select_egf_profile=True)
    record=json.loads(dest.read_bytes())
    assert set(record["genes"])==set(PANEL)|set(TARGETS)
    assert record["rna_regulation"]["cell_cycle_training_series"]=="GSE282654"


def test_live_joint_cell_outputs_all_24_positive_rna_curves(tmp_path):
    import json
    import subprocess
    dest=tmp_path/"joint-response.json"
    subprocess.run([sys.executable,str(ROOT/"scripts/simulate_mcf10a.py"),"--rna-regulation","mixed-cycle",
                    "--ligand","EGF","--dose-nm","3.12","--minutes","0,20","--output",str(dest)],check=True)
    for case in json.loads(dest.read_bytes())["cases"]:
        assert len(case["RNA"])==24
        assert case["RNA"]["CCNA2"]["own_initial_fold"][0]==1
        assert all(min(trace["nM"])>0 for trace in case["RNA"].values())
