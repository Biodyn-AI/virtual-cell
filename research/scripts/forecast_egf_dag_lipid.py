"""Freeze native total- and free-DAG amounts at the four lipid-MS assay clocks."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

DAG={'DAG','DAG_GRP','DAG_PKC','RasD_DAG_GRP','RKIP_DAG_PKC'}
PLAN=ROOT/'docs/HGF_RECEPTOR_ADAPTATION_AND_DAG_PLAN.md'


def dag_projection(amounts):
    require(set(amounts)==DAG,'DAG moiety is incomplete')
    return dict(free=amounts['DAG'],total=sum(amounts.values()))


def verify_moiety(model):
    require({s.getId() for s in model.getListOfSpecies() if 'DAG' in s.getId()}==DAG,'Unregistered DAG species')
    edges={}
    for reaction in model.getListOfReactions():
        left={q.getSpecies():q.getStoichiometry() for q in reaction.getListOfReactants() if q.getSpecies() in DAG}
        right={q.getSpecies():q.getStoichiometry() for q in reaction.getListOfProducts() if q.getSpecies() in DAG}
        if left or right:
            edges[reaction.getId()]=sum(right.values())-sum(left.values())
    require({k for k,v in edges.items() if v>0}=={f'vRP27_{i}' for i in range(1,30)} and
            {k for k,v in edges.items() if v<0}=={'vPd9','vPd10','vPd40','vPd51','vPd63'} and
            all(v in (-1.,0.,1.) for v in edges.values()),'Changed DAG formation or loss ledger')
    return edges


def forecast(hours):
    import libsbml
    from fit_erk_rna_response import background
    from fit_hgf_signal_availability import trajectory
    from forecast_met_plc_transfer import kinetic_state
    from vhcell.rna_regulation_profiles import build_research_profile

    xml,evidence=build_research_profile(background(),'flat90-pol2',RESULTS)
    document=libsbml.readSBMLFromString(xml);model=document.getModel()
    ledger=verify_moiety(model);rhs,ready,_=kinetic_state(xml,hours,1e-9)
    times=[0.,.25,.5,1.,2.];record={}
    for condition,concentration in [('vehicle',0.),('EGF',1.56)]:
        states=trajectory(rhs,ready,'E',concentration,times,1e-9)
        pools={s:states[rhs.species.index(s)]*model.getCompartment(model.getSpecies(s).getCompartment()).getSize()
               for s in sorted(DAG)}
        v=dag_projection(pools)
        require(all(np.all(np.isfinite(x)) and np.min(x)>0 for x in v.values()),'Nonpositive assay projection')
        record[condition]=dict(pools={s:a.tolist() for s,a in pools.items()},**{s:a.tolist() for s,a in v.items()})
    return dict(minutes=times,withdrawal_h=hours,EGF_ng_ml=10.,model_sha256=sha256(xml.encode()).hexdigest(),
                rna_profile=evidence['profile'],source_edges=ledger,units='nmol',arms=record,
                plan_sha256=sha(PLAN),code_sha256=sha(Path(__file__)),
                source_zip_sha256='9514af12fc0e9cdf1ecdae3d65b093e63b9bfebacc82fbda1efba8f485af544a')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('hours',type=int,choices=(16,18))
    h=parser.parse_args().hours;path=RESULTS/f'acute_egf_dag_{h}h_freeze.json.gz';save(path,forecast(h));print(sha(path))
