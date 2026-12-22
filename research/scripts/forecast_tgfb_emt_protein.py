"""Freeze and replay whole-protein amounts in the intact SMAD-to-nine-chain model."""
import argparse
import csv
from io import StringIO
from pathlib import Path
import re

import libsbml
import numpy as np

from score_flat90_transfer import ROOT, RESULTS, require, read_json, save, sha
from simulate_egfr_kinase_block import OBS
from vhcell.ieg_protein import NATIVE_COLUMNS, read_observables

COLUMNS={**NATIVE_COLUMNS,'DUSP6':'MKP3','MAPK1':'ERK','RPS6KA4':'RSK','TNFRSF10A':'R'}
SHARED={'MAPK1':{'MAPK1','MAPK3'},'RPS6KA4':{'RPS6KA1','RPS6KA2','RPS6KA3','RPS6KA4'},
        'TNFRSF10A':{'TNFRSF10A','TNFRSF10B'}}
WORKBOOK_SHA='b7f656e4e452cf7518ea6f08aa4b927453f56b2828307747f5e514a1f8f8ae49'


def total_weights(model,species):
    table=list(csv.DictReader(StringIO(read_observables(OBS)),delimiter='\t'))
    tracked={r[''] for r in table if any(float(r[c]) for c in COLUMNS.values())}
    translations={}
    for rx in model.getListOfReactions():
        if re.fullmatch(r'vTL\d+',rx.getId()) and any(p.getSpecies() in tracked for p in rx.getListOfProducts()):
            law=libsbml.formulaToL3String(rx.getKineticLaw().getMath())
            owner,=set(re.findall(r'\bm_([A-Z0-9]+)\b',law))
            for product in rx.getListOfProducts():
                translations.setdefault(product.getSpecies(),set()).add(owner)
    vectors={}
    for gene,column in COLUMNS.items():
        members={row['']:float(row[column]) for row in table if float(row[column])}
        sources=set().union(*(translations.get(s,set()) for s in members))
        require(sources==SHARED.get(gene,{gene}), 'Unexpected native stock identity for '+gene)
        if gene in SHARED:
            continue
        require(set(members)<=set(species), 'Unaccounted whole-protein species')
        weights=np.zeros(len(species))
        for s,count in members.items():
            weights[species.index(s)]=count*model.getCompartment(model.getSpecies(s).getCompartment()).getSize()
        vectors[gene]=weights
    return vectors


def forecast(variant,directory):
    from simulate_mcf10a_tgfb_response import simulate

    workbook=directory/'WCP-companion.xlsx'
    require(sha(workbook)==WORKBOOK_SHA,'Different unopened WCP workbook')
    previous_path=RESULTS/f'tgfb_nine_finite_{variant}_tight.json.gz'
    previous=read_json(previous_path)
    enriched=simulate([200.,400.],previous['minutes'],variant,'tight',extra_protein_weights=total_weights)
    changes={k:set(a['protein_nmol'])-set(previous['arms'][k]['protein_nmol']) for k,a in enriched['arms'].items()}
    require(all(s==set(COLUMNS)-set(SHARED)-{'MYC'} for s in changes.values()),'Original output roster changed')
    comparison={**enriched,'arms':{k:{**a,'protein_nmol':{g:y for g,y in a['protein_nmol'].items() if g not in changes[k]}}
                             for k,a in enriched['arms'].items()}}
    require(comparison==previous,'Old physiological, metabolic, synthesis or RNA output changed')
    return dict(native_replay_sha256=sha(previous_path), integrated=enriched, whole_protein_symbols=sorted(set(COLUMNS)-set(SHARED)),
                shared_pools={g:sorted(xs) for g,xs in SHARED.items()}, source_sha256=WORKBOOK_SHA,
                plan_sha256=sha(ROOT/'docs/TGFB_BOSTON_PROTEIN_TRANSFER_PLAN.md'), observer_sha256=sha(OBS),
                runner_sha256=sha(Path(__file__)),integrated_solver_sha256=sha(ROOT/'scripts/simulate_mcf10a_tgfb_response.py'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant',choices=['direct','delayed'])
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    path=RESULTS/f'tgfb_boston_total_proteins_{args.variant}.json.gz'
    save(path,forecast(args.variant,args.directory))
    print(sha(path))
