"""Predict pAKT upon cross-ligand stimulation after the registered three-hour background."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path

import numpy as np
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha

PLAN=ROOT/'docs/LYASHENKO_HGF_AKT_RESERVE.md'
BACKGROUNDS={'HGF':(.38,.69,1.23,2.22,4.),'E':(.16,.4,1.,2.5)}
SHOTS={'HGF':4.,'E':2.5}
FIRST_DOSES=[0.,*[10.**(x/2.) for x in range(-4,5)]]
FIRST_TIMES=[0,5,10,15,30,45,90,180]
ARMS=('nominal','reduced_input','met_plc')


def second_stimulus(species,state,background,stimulus,dose,retained,meaning):
    require(isfinite(retained) and 0<=retained<=1 and dose>=0 and meaning in ('added','final'),'Invalid exposure volume or dose')
    changed=np.array(state,copy=True)
    for ligand in ('E','HGF'):
        changed[species.index(ligand)]*=retained
    i=species.index(stimulus)
    if meaning=='final' and stimulus==background:
        changed[i]=dose
    else:
        changed[i]+=dose
    return changed


def run(arm):
    from fit_erk_rna_response import background,solve
    from fit_hgf_signal_availability import FIT,HGF_MASS,trajectory
    from fit_met_plc_catalysis import OUTPUT,model_xml
    from forecast_met_plc_transfer import kinetic_state
    from vhcell.rna_regulation_profiles import build_research_profile
    original=read_json(FIT);plc=read_json(OUTPUT)
    if arm=='met_plc':
        xml=model_xml(plc);expected=plc['sbml_sha256']
    else:
        xml,_=build_research_profile(background(),'flat90-pol2',RESULTS);expected=original['sbml_sha256']
    require(sha256(xml.encode()).hexdigest()==expected,'Reservation cell digest changed')
    fraction=original['fraction'] if arm=='reduced_input' else 1.
    concentrations={'E':1.56/10,'HGF':fraction/HGF_MASS}
    tol=1e-9
    rhs,ready,weights=kinetic_state(xml,20,tol)
    def amounts(states):
        return {k:(weights[k]@states).tolist() for k in ('known_S473_AKT','undetermined_mono_AKT','total_AKT')}
    reference=amounts(solve(rhs,ready,[0,180,190],tol).y[:,-1])
    first={str(d):amounts(trajectory(rhs,ready,'E',d*concentrations['E'],FIRST_TIMES,tol)) for d in FIRST_DOSES}
    conditions={}
    for ligand,levels in BACKGROUNDS.items():
        conditions[ligand]={}
        for dose in levels:
            exposed=trajectory(rhs,ready,ligand,dose*concentrations[ligand],[0,180],tol)[:,-1]
            baseline=amounts(solve(rhs,exposed,[0,10],tol).y[:,-1])
            responses={}
            for shot,concentration in SHOTS.items():
                responses[shot]={}
                for retained in (.5,.75,1.):
                    for meaning in (('added','final') if ligand==shot else ('added',)):
                        state=second_stimulus(rhs.species,exposed,ligand,shot,concentration*concentrations[shot],retained,meaning)
                        responses[shot][f'{retained}_{meaning}']=amounts(solve(rhs,state,[0,10],tol).y[:,-1])
            conditions[ligand][str(dose)]=dict(no_second_stimulus_nmol=baseline,stimulus_nmol=responses)
    return dict(arm=arm,sbml_sha256=expected,available_HGF_fraction=fraction,donor_HGF_fit_sha256=sha(FIT),
                donor_MET_PLC_fit_sha256=sha(OUTPUT),protocol_sha256=sha(PLAN),forecaster_sha256=sha(Path(__file__)),
                wash_hours=20,background_min=180,second_exposure_min=10,background_ng_ml=BACKGROUNDS,shot_ng_ml=SHOTS,
                unstimulated_at_190_nmol=reference,conditions=conditions,first_step_EGF_ng_ml=FIRST_DOSES,
                first_step_min=FIRST_TIMES,first_step_nmol=first)
    

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('arm',choices=ARMS)
    arm=cli.parse_args().arm
    save(RESULTS/f'lyashenko_akt_{arm}.json.gz',run(arm))
