"""Trace S473-family AKT epitope states and forecast the acute matched-ligand fractions."""
import argparse
import csv
from hashlib import sha1,sha256
from math import isfinite,log2
from pathlib import Path

from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha

DUAL={'ppAKT','PIP3_ppAKT','ppAKT_BAD','ppAKT_MDM2','GSK3b_ppAKT','TSC2_ppAKT','FOXO_ppAKT'}
AMBIGUOUS={'pAKT'}
LOOP_ONLY={'PIP3_pAKT','PIP3_pAKT_mTORC2'}
UNMODIFIED={'AKT','PIP3_AKT','PIP3_AKT_PIP3_PDK1','AKTi_AKT'}
PLAN=ROOT/'docs/ACCORNERO_AKT_S473_PLAN.md'
FROZEN_FIT=RESULTS/'hgf_erk_availability_fit.json.gz'
ERK=RESULTS/'hgf_acute_total_erk_forecast.json.gz'
DIRECT_EDGES={
    'vP116':{'PIP3_AKT_PIP3_PDK1':-1,'PIP3_PDK1':1,'PIP3_pAKT':1},
    'vP120':{'PIP3_pAKT_mTORC2':-1,'mTORC2':1,'PIP3_ppAKT':1},
    'vP178':{'ppAKT':-1,'pAKT':1},'vP179':{'pAKT':-1,'AKT':1}}


def verify_akt_reactions(edges):
    for name,participants in DIRECT_EDGES.items():
        require(edges.get(name)==participants,'AKT reaction identity changed: '+name)


def occupancy_bounds(hgf,egf):
    fixed=[];included=[];shared=[];separate=[]
    for arm in (hgf,egf):
        require(all(len(arm[k])==len(hgf['certain']) for k in ('certain','ambiguous','total')),'Wrong AKT clock')
        require(all(0<c<=c+a<=t and isfinite(t) for c,a,t in zip(arm['certain'],arm['ambiguous'],arm['total'])),
                'Invalid AKT occupancy')
    for i in range(len(hgf['total'])):
        hu,eu=hgf['certain'][i]/hgf['total'][i],egf['certain'][i]/egf['total'][i]
        hf=hu+hgf['ambiguous'][i]/hgf['total'][i];ef=eu+egf['ambiguous'][i]/egf['total'][i]
        fixed.append(log2(hu/eu));included.append(log2(hf/ef))
        shared.append(sorted((fixed[-1],included[-1])))
        separate.append([log2(hu/ef),log2(hf/eu)])
    return dict(certain_only=fixed,include_free_mono=included,shared_assignment_bounds=shared,
                separate_assignment_bounds=separate)


def source_ledger(model):
    from vhcell.signaling import PINNED_ASSETS
    source=ROOT/'data/sparced/input_files'
    file_ids={}
    for name in ('Observables.txt','Species.txt','StoicMat.txt','Ratelaws.txt'):
        body=(source/name).read_bytes()
        github=sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
        require((len(body),github)==PINNED_ASSETS['input_files/'+name],'Changed pinned source '+name)
        file_ids[name]=sha256(body).hexdigest()
    with (source/'Observables.txt').open() as f:
        total={r['']:float(r['AKT']) for r in csv.DictReader(f,delimiter='\t') if float(r['AKT'])!=0}
    require(set(total)==DUAL|AMBIGUOUS|LOOP_ONLY|UNMODIFIED and set(total.values())=={1.},'Changed total AKT ledger')
    with (source/'Species.txt').open() as f:
        species={r['species']:r for r in csv.DictReader(f,delimiter='\t') if r['species'] in total}
    ledger={}
    for s,r in species.items():
        require({'AKT1','AKT2'}<=set(r['Annotation_HGNC'].split()),'Changed AKT isoform identity')
        compartment=model.getSpecies(s).getCompartment()
        require(compartment==r['compartment'],'AKT compartment mismatch for '+s)
        ledger[s]=dict(compartment=compartment,volume_liters=model.getCompartment(compartment).getSize(),
                       state='hydrophobic_motif' if s in DUAL else 'undetermined_mono' if s in AMBIGUOUS
                       else 'activation_loop_only' if s in LOOP_ONLY else 'unmodified')
    require(set(ledger)==set(total),'Missing molecular species')
    edges={k:{} for k in DIRECT_EDGES};mono={}
    with (source/'StoicMat.txt').open() as f:
        rows=csv.reader(f,delimiter='\t');names=next(rows);indices={k:names.index(k) for k in edges}
        for row in rows:
            if row[0]=='pAKT':
                mono={k:float(v) for k,v in zip(names[1:],row[1:]) if float(v)}
            for k,i in indices.items():
                if float(row[i]):
                    edges[k][row[0]]=float(row[i])
    verify_akt_reactions(edges)
    require(mono=={'vP178':1.,'vP179':-1.,'vPd31':-1.},'Other sources or sinks for free monophospho AKT')
    actual={}
    for name in edges:
        rxn=model.getReaction(name)
        require(rxn is not None,'Missing SBML reaction '+name)
        actual[name]={r.getSpecies():-r.getStoichiometry() for r in rxn.getListOfReactants()}
        actual[name].update({r.getSpecies():r.getStoichiometry() for r in rxn.getListOfProducts()})
    verify_akt_reactions(actual)
    return ledger,dict(source_sha256=file_ids,source_edges=edges,xml_edges=actual,free_mono_edges=mono)


def forecast(grade):
    import libsbml
    import numpy as np
    from fit_hgf_signal_availability import preparation,trajectory,HGF_MASS
    from fit_erk_rna_response import background
    from vhcell.rna_regulation_profiles import build_research_profile
    require(sha(ERK)=='52242dac5ca7fecfa57d6e4d9343aab9baff22b45321f157c098733838790f00','Changed ERK protocol')
    earlier=read_json(ERK);fit=read_json(FROZEN_FIT)
    require(earlier['fit_sha256']==sha(FROZEN_FIT),'Changed HGF donor')
    rtol=1e-9 if grade=='tight' else 1e-8
    rhs,prepared,_,xml_sha=preparation(rtol,24)
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(sha256(xml.encode()).hexdigest()==xml_sha==earlier['sbml_sha256'],'Changed experimental cell XML')
    ledger,source=source_ledger(libsbml.readSBMLFromString(xml).getModel())
    minutes=[0,10,30,60];arms={}
    for label,ligand,dose in [('PBS','HGF',0.),('EGF','E',20*1.56/10),('HGF_nominal','HGF',20/HGF_MASS),
                              ('HGF_fitted','HGF',20*fit['fraction']/HGF_MASS)]:
        states=trajectory(rhs,prepared,ligand,dose,minutes,rtol)
        amounts={s:states[rhs.species.index(s)]*r['volume_liters'] for s,r in ledger.items()}
        arms[label]={k:np.sum([amounts[s] for s in sorted(group)],axis=0).tolist()
                     for k,group in [('certain',DUAL),('ambiguous',AMBIGUOUS),('total',set(ledger))]}
    projections={name:occupancy_bounds(arms[name],arms['EGF']) for name in ('HGF_nominal','HGF_fitted')}
    return dict(minutes=minutes,whole_cell_AKT_nmol=arms,log2_HGF_vs_EGF=projections,source_ledger=ledger,
                source_verification=source,grade=grade,withdrawal_hours=24,nominal_ng_ml=20,fit_fraction=fit['fraction'],
                sbml_sha256=xml_sha,fit_sha256=sha(FROZEN_FIT),plan_sha256=sha(PLAN),scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('grade',choices=('standard','tight'))
    grade=cli.parse_args().grade
    save(RESULTS/f'accornero_akt_{grade}.json.gz',forecast(grade))
