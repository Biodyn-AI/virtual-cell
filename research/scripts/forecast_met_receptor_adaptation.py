"""Trace surface receptor, lipid and AKT pools during matched HGF and EGF histories."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from forecast_egf_dag_lipid import DAG, PLAN
from forecast_lyashenko_hgf import ARMS, BACKGROUNDS, SHOTS, second_stimulus
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

FIGURE_DOSES={'HGF':[.31,.49,.78,1.25,2.], 'E':[.039,.078,.16,.31,.625,1.25]}
SOURCE_MAT='segfr_150_180mins_doseresponse.mat'
MAT_HASH='dd89b23c3c17e74ff8704c540685c65e8a9763b470fbae84e6d6730825c8c571'
FIG_HASH='9c45d52c14131e31759c4fc6c8fbd55ffe3220a3960f418bcb42c88b7aa06ee0'


def receptor_groups(records,receptor):
    require(records.get(receptor)==1. and all(w in (1.,2.) for w in records.values()),'Invalid receptor ledger')
    internal={s:w for s,w in records.items() if 'int' in s}
    surface={s:w for s,w in records.items() if s not in internal}
    require(internal and surface,'Incomplete receptor partition')
    return dict(total=records,surface=surface,internal=internal,free={receptor:1.})


def observe_receptors(model,species):
    with (ROOT/'data/sparced/input_files/Observables.txt').open() as stream:
        records=list(csv.DictReader(stream,delimiter='\t'))
    receptors={}
    weights={}
    for gene,label,rows,ids in [('Met','MET',33,(20,21)),('E1','EGFR',158,(*range(1,9),11,16))]:
        groups=receptor_groups({r['']:float(r[gene]) for r in records if float(r[gene])},gene)
        require(len(groups['total'])==rows,'Changed receptor moiety coverage')
        receptors[label]=groups
        # Families 5 and 8 directly transfer ligand-bound dimers across the membrane.
        # The compartment ID alone cannot distinguish these source pools.
        for family,source,target in [(5,'surface','internal'),(8,'internal','surface')]:
            matched=0
            for i in ids:
                reaction=model.getReaction(f'vRP{family}_{i}')
                require(reaction is not None and reaction.getNumReactants()==reaction.getNumProducts()==1,
                        'Ambiguous receptor-location transfer')
                a=reaction.getReactant(0).getSpecies();b=reaction.getProduct(0).getSpecies()
                if a in groups['total']:
                    require(groups[source].get(a)==groups[target].get(b) and a in groups[source] and b in groups[target],
                            'Receptor copy identity changed during location transfer')
                    matched+=1
            require(matched==len(ids),'Missing receptor transport example')
        weights.update({label+'_'+k:v for k,v in groups.items()})
    from vhcell.pip3_intervention import PIP3_WEIGHTS
    weights.update(PIP3_total=PIP3_WEIGHTS,PIP3_free={'PIP3':1.},PIP2_free={'PIP2':1.},DAG_total={s:1. for s in DAG})
    matrix={}
    for k,group in weights.items():
        w=np.zeros(len(species))
        for s,count in group.items():
            compartment=model.getSpecies(s).getCompartment()
            w[species.index(s)]=count*model.getCompartment(compartment).getSize()
        matrix[k]=w
    return receptors,matrix


def forecast(arm,source):
    import libsbml
    from fit_erk_rna_response import background,solve
    from fit_hgf_signal_availability import FIT,HGF_MASS,trajectory
    from fit_met_plc_catalysis import OUTPUT,model_xml
    from forecast_met_plc_transfer import kinetic_state
    from vhcell.rna_regulation_profiles import build_research_profile

    require(sha(source/SOURCE_MAT)==MAT_HASH and sha(source/'surface-supplement.jpg')==FIG_HASH,'Unregistered assay source')
    # Only the design vector is loaded while forecasts are open.
    doses=loadmat(source/SOURCE_MAT,variable_names=['doses'])['doses'].ravel().tolist()
    require(len(doses)==19 and doses[0]==0 and all(b>=a for a,b in zip(doses,doses[1:])),'Changed surface EGFR dose design')
    if arm=='met_plc':
        xml=model_xml(read_json(OUTPUT))
    else:
        xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    legacy_path=RESULTS/f'lyashenko_akt_{arm}.json.gz';legacy=read_json(legacy_path)
    require(sha256(xml.encode()).hexdigest()==legacy['sbml_sha256'] and legacy['donor_HGF_fit_sha256']==sha(FIT),
            'Original kinase forecast changed')
    tol=1e-9;rhs,ready,akt=kinetic_state(xml,20,tol)
    document=libsbml.readSBMLFromString(xml);receptors,weights=observe_receptors(document.getModel(),rhs.species)
    weights['pAKT']=akt['known_S473_AKT']
    def project(state):
        return {k:(w@state).tolist() for k,w in weights.items()}
    conversion={'E':1.56/10,'HGF':legacy['available_HGF_fraction']/HGF_MASS}
    traces={};switch={}
    for ligand in ('E','HGF'):
        traces[ligand]={};switch[ligand]={}
        all_doses=set(FIGURE_DOSES[ligand])|set(BACKGROUNDS[ligand])|{0.}
        if ligand=='E':
            all_doses.update(doses)
        for dose in sorted(all_doses):
            state=trajectory(rhs,ready,ligand,dose*conversion[ligand],[0,150,180],tol)
            traces[ligand][str(dose)]=project(state)
            if dose not in BACKGROUNDS[ligand]:
                continue
            end=state[:,-1];pulses={}
            for shot_concentration in (0.,SHOTS[ligand]):
                changed=second_stimulus(rhs.species,end,ligand,ligand,shot_concentration*conversion[ligand],.75,'added')
                pulses[str(shot_concentration)]=project(solve(rhs,changed,[0,10],tol).y[:,-1])
            true=legacy['conditions'][ligand][str(dose)]['stimulus_nmol'][ligand]['0.75_added']['known_S473_AKT']
            require(abs(pulses[str(SHOTS[ligand])]['pAKT']/true-1)<2e-7,'Original pAKT switch forecast changed')
            switch[ligand][str(dose)]=pulses
    return dict(arm=arm,model_sha256=legacy['sbml_sha256'],condition_hours=20,times_min=[0,150,180],after_shot_min=10,
                figure_doses=FIGURE_DOSES,source_mat_doses=doses,modelled_pools_nmol=traces,homologous_switch_nmol=switch,
                receptors=receptors,fit_sha256=sha(OUTPUT),original_pAKT_forecast_sha256=sha(legacy_path),
                source_sha256={SOURCE_MAT:MAT_HASH,'surface-supplement.jpg':FIG_HASH},plan_sha256=sha(PLAN),
                code_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('arm',choices=ARMS);cli.add_argument('source',type=Path)
    a=cli.parse_args();p=RESULTS/f'met_adaptation_surface_{a.arm}_forecast.json.gz';save(p,forecast(a.arm,a.source));print(sha(p))
