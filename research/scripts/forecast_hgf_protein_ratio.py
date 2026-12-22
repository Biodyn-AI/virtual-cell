"""Forecast the whole-cell phospho-ERK/total-ERK ratio for the independent matched ligand immunoblots."""
from pathlib import Path
import libsbml
import numpy as np

from fit_erk_rna_response import background
from fit_hgf_signal_availability import FIT,HGF_MASS,preparation,trajectory
from predict_erk_gse282654 import AUDIT
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from vhcell.rna_regulation_profiles import build_research_profile


def forecast():
    fitted=read_json(FIT)
    rhs,prepared,phospho,digest=preparation(1e-9,24)
    require(digest==fitted['sbml_sha256'],'Frozen cell changed')
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel();total=np.zeros(len(rhs.species))
    # All 22 source protein species contain one ERK moiety. Convert each concentration to cellular amount.
    ledger=read_json(ROOT/AUDIT)['source_erk_species']
    require(len(ledger)==22,'Total ERK roster changed')
    for name,row in ledger.items():
        total[rhs.species.index(name)]=model.getCompartment(row['compartment']).getSize()
    doses={'PBS':('E',0.),'EGF':('E',3.12),'HGF_nominal':('HGF',20/HGF_MASS),'HGF_fitted':('HGF',20*fitted['fraction']/HGF_MASS)}
    times=[0,10,30,60];panels={}
    for arm,(ligand,dose) in doses.items():
        states=trajectory(rhs,prepared,ligand,dose,times,1e-9)
        p=phospho@states;t=total@states
        require(np.all((0<p)&(p<=t)),'Invalid phospho-ERK occupancy')
        panels[arm]=dict(phospho_nmol=p.tolist(),total_nmol=t.tolist(),phospho_fraction=(p/t).tolist())
    direct={arm:np.log2(np.array(panels[arm]['phospho_fraction'])/panels['EGF']['phospho_fraction']).tolist()
            for arm in ('HGF_nominal','HGF_fitted')}
    return dict(minutes=times,withdrawal_hours=24,nominal_ng_ml=20,pools=panels,log2_HGF_relative_to_EGF=direct,
                fit_sha256=sha(FIT),sbml_sha256=digest,source_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'hgf_acute_total_erk_forecast.json.gz',forecast())
