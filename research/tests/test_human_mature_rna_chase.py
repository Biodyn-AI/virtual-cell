from math import log, sqrt
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from fit_human_mature_rna_chase import estimate


def samples():
    return [dict(hour=h,rep=r,spike_ng_each=m,nMap_IVT_AGP23=n,nMap_IVT_OBF5=2*n)
            for h,r,m,n in [(2,1,1,100),(2,2,1,200),(6,1,.25,25),(6,2,.25,50)]]


def test_four_hour_interval_and_spike_mass_reproduce_known_loss():
    row=estimate([100,200,25,50],samples(),240.)
    assert row['eligible']
    assert row['observed_fraction']==pytest.approx(.25)
    assert row['empirical_half_min']==pytest.approx(120)
    assert row['shrunk_multiplier']==pytest.approx(sqrt(2))
    assert row['full_multiplier']==pytest.approx(2)
    assert all(v==pytest.approx(log(4)/240) for rates in row['replicate_rates_per_min'].values() for v in rates)


def test_excludes_either_spike_growth_and_precise_direction_with_inconsistent_rates():
    altered=samples()
    altered[3]['nMap_IVT_OBF5']=10
    failed=estimate([100,200,25,50],altered,240.)
    assert not failed['eligible'] and failed['reason']=='nondeclining replicate or spike'
    inconsistent=estimate([100,200,25,170],samples(),240.)
    assert not inconsistent['eligible'] and inconsistent['reason']=='rates span more than threefold'
    weak=estimate([100,200,9,50],samples(),240.)
    assert not weak['eligible'] and weak['shrunk_multiplier']==1


def test_does_not_reuse_two_hour_multiplier_or_relabel_unmatched_replicates():
    wrong=samples()
    wrong[2]['hour']=2
    with pytest.raises(ValueError):
        estimate([100,200,25,50],wrong,240.)
    wrong=samples()
    wrong[3]['rep']=1
    with pytest.raises(ValueError):
        estimate([100,200,25,50],wrong,240.)


def test_normal_cli_exports_only_registered_balanced_reactions(tmp_path,monkeypatch):
    import gzip,json
    from hashlib import sha256
    libsbml=pytest.importorskip("libsbml")
    import simulate_dusp6_feedback as cli
    from fit_human_mature_rna_chase import FIT
    from vhcell.rna_regulation_profiles import PROFILE_DIGESTS
    root=Path(__file__).resolve().parents[1]
    if not (root/"data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml").is_file():
        pytest.skip("The source model is installed on the remote server")
    record=json.load(gzip.open(FIT))["models"]["shrunk"]
    assert PROFILE_DIGESTS["flat90-mature-chase"]==record["sbml_sha256"]
    dest=tmp_path/"late-chase.xml"
    monkeypatch.setattr(sys,"argv",["simulate_mcf10a.py","--rna-regulation","flat90-mature-chase","--export-sbml",str(dest)])
    cli.main(select_egf_profile=True)
    assert sha256(dest.read_bytes()).hexdigest()==record["sbml_sha256"]
    doc=libsbml.readSBMLFromFile(str(dest))
    model=doc.getModel()
    installed={p.getId().removeprefix("flat_turnover_factor_"):p.getValue() for p in model.getListOfParameters()
               if p.getId().startswith("flat_turnover_factor_")}
    assert installed==pytest.approx(record["multipliers"],rel=1e-14) and "CDH1" not in installed
    for gene in installed:
        key="flat_turnover_factor_"+gene
        affected=[r.getId() for r in model.getListOfReactions() if key in libsbml.formulaToL3String(r.getKineticLaw().getMath())]
        assert len(affected)==2 and affected[1]==affected[0].replace("vTC","vTCd",1)
