"""Check the promoter hypothesis against the signed native rates and gene wiring."""
import json
from pathlib import Path

import pytest

libsbml = pytest.importorskip("libsbml")
roadrunner = pytest.importorskip("roadrunner")

from vhcell.dusp6_feedback import build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.fos_refractory import AVAILABLE, FosRefractory, build_fos_sbml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sources():
    path = ROOT / "data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml"
    if not path.is_file():
        pytest.skip("Pinned human-cell model lives on the compute server")
    parameters = json.loads((ROOT / "results/dusp6_memory_candidate.json").read_text())["parameters"]
    parent = build_feedback_sbml(path.read_text(), Dusp6Memory(**parameters))
    return parent, build_fos_sbml(parent, FosRefractory(0.003, 0.0001))


def test_only_fos_transcription_changes(sources):
    before, after = [libsbml.readSBMLFromString(source).getModel() for source in sources]
    assert after.getNumSpecies() == before.getNumSpecies() + 1
    assert after.getNumReactions() == before.getNumReactions() + 2
    for reaction in before.getListOfReactions():
        if reaction.getId() != "vTC98":
            assert reaction.toSBML() == after.getReaction(reaction.getId()).toSBML()
    for species in before.getListOfSpecies():
        assert species.toSBML() == after.getSpecies(species.getId()).toSBML()
    for parameter in before.getListOfParameters():
        assert parameter.toSBML() == after.getParameter(parameter.getId()).toSBML()
    assert after.getSpecies(AVAILABLE).getInitialConcentration() == 1


def test_executable_promoter_equations(sources):
    native, candidate = [roadrunner.RoadRunner(source) for source in sources]
    rest = native["[pcFos_cJun]"]
    for ap1, available in [(0, 1), (rest, 1), (2 * rest, 1), (3 * rest, 0.4), (3 * rest, 0)]:
        native["[pcFos_cJun]"] = candidate["[pcFos_cJun]"] = ap1
        candidate["[" + AVAILABLE + "]"] = available
        assert candidate["vTC98"] == pytest.approx(native["vTC98"] * available, rel=1e-12, abs=1e-29)
        assert candidate["vTCd98"] == pytest.approx(native["vTCd98"], rel=1e-12, abs=1e-29)
        drive = 1 - rest / max(rest, ap1)
        expected = 0.0001 * (1 - available) - 0.003 * drive * available
        flow = (candidate["fos_promoter_recovery"] - candidate["fos_promoter_loss"]) / candidate["Cytoplasm"]
        assert flow == pytest.approx(expected, rel=1e-12, abs=1e-16)


def test_incompatible_inputs(sources):
    source, edited = sources
    for incompatible in (edited, source.replace("k2818_2", "changed_FOS_gain")):
        with pytest.raises(ValueError):
            build_fos_sbml(incompatible, FosRefractory(0, 0))
    for pair in [(-1, 0.1), (0.1, float("inf")), (float("nan"), 0)]:
        with pytest.raises(ValueError):
            FosRefractory(*pair)
