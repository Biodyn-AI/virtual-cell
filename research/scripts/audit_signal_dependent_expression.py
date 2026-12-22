#!/usr/bin/env python3
"""Source-only candidate audit and rate replay on existing accepted traces.

No trajectory is integrated and no source/model/reference input is modified.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re

import libsbml
import numpy as np
import roadrunner

NATIVE_SHA256 = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
MANE_SHA256 = 'd26e5eaeca07b06143e9094cb577bf9e8dea7bb25f13c27f4ec2085ff26b49f9'
ASSETS = {
    'GeneReg.txt': (3126, '29c82841a4ecbfabdc00bf93208b8a836a065574'),
    'OmicsData.txt': (11375, 'd543e01b5cb14e8d1c8f7723a69d431917d46753'),
    'Ratelaws.txt': (72048, 'aacc765df3455557c228852d7b3b9cca91c8cd47'),
    'Species.txt': (96093, '9e4d3f858618f67aaeeee779d4e578d92f85f1ad'),
}
SELECTED = {'DUSP6': (92, 'MKP3', 'k2812', 'k94', 'k2953', 'k2530', 'k2671'),
            'SPRY2': (68, 'Sp', 'k2788', 'k70', 'k2929', 'k2506', 'k2647')}
CONDITIONS = ('no_EGF', 'EGF_1nM', 'EGF_1nM_tight')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def symbols(node):
    if node is None:
        return set()
    found = {node.getName()} if node.isName() else set()
    for index in range(node.getNumChildren()):
        found.update(symbols(node.getChild(index)))
    return found


def reaction_record(reaction, model):
    return {'id': reaction.getId(),
        'reactants': {x.getSpecies(): x.getStoichiometry() for x in reaction.getListOfReactants()},
        'products': {x.getSpecies(): x.getStoichiometry() for x in reaction.getListOfProducts()},
        'modifiers': [x.getSpecies() for x in reaction.getListOfModifiers()],
        'formula': libsbml.formulaToL3String(reaction.getKineticLaw().getMath()),
        'parameters': {name: {'value': model.getParameter(name).getValue(),
            'constant': model.getParameter(name).getConstant(), 'declared_units': model.getParameter(name).getUnits()}
            for name in sorted(symbols(reaction.getKineticLaw().getMath())) if model.getParameter(name) is not None}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Preserve previous evidence')
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    native = Path('data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml')
    mane_path = Path('results/mane_sequence_audit.json')
    if digest(native) != NATIVE_SHA256 or digest(mane_path) != MANE_SHA256:
        raise ValueError('Pinned model/reference ledger changed')
    snapshots = {str(native): NATIVE_SHA256, str(mane_path): MANE_SHA256}
    tables, receipts = {}, {}
    for name, (size, blob) in ASSETS.items():
        path = Path('data/sparced/input_files')/name
        body = path.read_bytes()
        if len(body) != size or hashlib.sha1(f'blob {len(body)}\0'.encode()+body).hexdigest() != blob:
            raise ValueError('Pinned upstream table changed: '+name)
        snapshots[str(path)] = hashlib.sha256(body).hexdigest()
        receipts[name] = {'bytes': size, 'git_blob_sha1': blob, 'sha256': snapshots[str(path)]}
        tables[name] = body.decode()
    gene_reg = list(csv.DictReader(tables['GeneReg.txt'].splitlines(), delimiter='\t'))
    omics = {row['gene']: row for row in csv.DictReader(tables['OmicsData.txt'].splitlines(), delimiter='\t')}
    source_species = {row[0]: row for row in csv.reader(tables['Species.txt'].splitlines(), delimiter='\t') if row}
    document = libsbml.readSBMLFromString(native.read_text())
    model = document.getModel()
    if model.getNumRules() or model.getNumEvents() or model.getNumInitialAssignments() or model.getNumFunctionDefinitions():
        raise ValueError('This source-only audit requires the reviewed reaction-only model')
    mane = json.loads(mane_path.read_text())
    statuses = {row['gene']: row['status'] for row in mane['gene_entries']}
    translation = [rx for rx in model.getListOfReactions() if re.fullmatch(r'vTL\d+', rx.getId())]
    owners = {}
    for rx in translation:
        for product in rx.getListOfProducts():
            owners.setdefault(product.getSpecies(), []).append(rx.getId())
    inventory, regulated = [], []
    for row in gene_reg:
        regulation = {key: value for key, value in row.items() if key and value.strip() not in {'0','0.0',''}}
        if not regulation:
            continue
        gene = row['']
        rna = 'm_'+gene
        births = [rx for rx in translation if rna in symbols(rx.getKineticLaw().getMath())]
        tc = [rx for rx in model.getListOfReactions() if re.fullmatch(r'vTC\d+',rx.getId())
              and any(x.getSpecies()==rna for x in rx.getListOfProducts())]
        if len(births) != 1 or len(tc) != 1:
            raise ValueError('Ambiguous RNA-specific source event: '+gene)
        products = [x.getSpecies() for x in births[0].getListOfProducts()]
        references = [x for x in mane['selected_summary_rows'] if x['symbol']==gene]
        item = {'gene': gene, 'RNA_compartment': model.getSpecies(rna).getCompartment(),
            'GeneReg_nonzero_cells': regulation, 'transcription': reaction_record(tc[0],model),
            'protein_birth': reaction_record(births[0],model), 'products': products,
            'product_compartments': {p:model.getSpecies(p).getCompartment() for p in products},
            'all_translation_owners_of_product': {p:owners[p] for p in products},
            'MANE_source_mapping_status': statuses[gene], 'MANE_reference_count': len(references)}
        inventory.append(item)
        regulated.append((gene, tc[0].getId(), rna))
    selected = {}
    for gene, (index, protein, tc_prefix, tl_prefix, decay_id, on_id, off_id) in SELECTED.items():
        item = next(x for x in inventory if x['gene']==gene)
        if (item['RNA_compartment'] != 'Cytoplasm' or item['products'] != [protein]
                or owners[protein] != ['vTL'+str(index)] or model.getSpecies(protein).getCompartment() != 'Cytoplasm'
                or item['MANE_source_mapping_status'] != 'MANE_reference_candidates_SPARCED_isoform_unresolved'):
            raise ValueError('A selected clean source boundary has changed')
        references = [row for row in mane['selected_summary_rows'] if row['symbol']==gene]
        if len(references) != 1 or references[0]['MANE_status'] != 'MANE Select':
            raise ValueError('Selected candidate requires one explicit ordinary reference pair')
        reference = references[0]
        gene_core = reference['Ensembl_Gene'].split('.')[0]
        annotations = {key: source_species[key] for key in ['m_'+gene,protein]}
        if any(re.findall(r'ENSG\d{11}', '\t'.join(row[3:])) != [gene_core] for row in annotations.values()):
            raise ValueError('RNA/protein source gene identity conflicts with MANE')
        reference_records = {}
        for key, accession in [('refseq_rna.fna.gz',reference['RefSeq_nuc']),('refseq_protein.faa.gz',reference['RefSeq_prot'])]:
            matches = [row for row in mane['selected_fasta_records'][key] if row['accession']==accession]
            if len(matches)!=1:
                raise ValueError('Missing/duplicate reference accession')
            reference_records[key] = matches[0]
        pair = next(row for row in mane['paired_RefSeq_Ensembl_comparisons'] if row['summary_record_index']==reference['summary_record_index'])
        if any(pair[key]['status']!='identical_reference_pair' for key in ['rna','protein']):
            raise ValueError('MANE provider references disagree')
        RNA_writers = {}
        for rx in model.getListOfReactions():
            net = (sum(x.getStoichiometry() for x in rx.getListOfProducts() if x.getSpecies()=='m_'+gene)
                   - sum(x.getStoichiometry() for x in rx.getListOfReactants() if x.getSpecies()=='m_'+gene))
            if net: RNA_writers[rx.getId()] = net
        if RNA_writers != {'vTC'+str(index):1., 'vTCd'+str(index):-1.}:
            raise ValueError('Unexpected RNA stoichiometric writer')
        if (item['protein_birth']['reactants'] or item['protein_birth']['products']!={protein:1.}
                or set(item['protein_birth']['modifiers'])!={'m_'+gene,'EIF4E'}):
            raise ValueError('Protein birth is not one reviewed owned event')
        if any(model.getSpecies(name).getCompartment()!='Cytoplasm' for name in ['ag_'+gene,'ig_'+gene]):
            raise ValueError('Concentration promoter-pool proof requires the shared compartment')
        for rx in [model.getReaction(prefix+str(index)) for prefix in ['vTC','vTCd','vTL','vGac','vGin']]:
            if rx.getKineticLaw().getNumLocalParameters() or rx.getKineticLaw().getNumParameters():
                raise ValueError('Local kinetic parameters would invalidate this global-parameter interpretation')
        a, i, rna = [model.getSpecies(name).getInitialConcentration() for name in ['ag_'+gene,'ig_'+gene,'m_'+gene]]
        volume = model.getCompartment('Cytoplasm').getSize()
        p = lambda name:model.getParameter(name).getValue()
        basal, induced, on, off, decay, ktl = [p(key) for key in [tc_prefix+'_1',tc_prefix+'_2',on_id,off_id,decay_id,tl_prefix+'_1']]
        if min(basal,induced,on,off,decay,ktl,p(tl_prefix+'_2'))<=0:
            raise ValueError('The nonnegative bound requires positive reviewed coefficients')
        promoter = [model.getReaction('vGac'+str(index)),model.getReaction('vGin'+str(index))]
        all_gene_writers = [rx.getId() for rx in model.getListOfReactions() if any(x.getSpecies() in {'ag_'+gene,'ig_'+gene}
            for x in list(rx.getListOfReactants())+list(rx.getListOfProducts()))]
        if set(all_gene_writers) != {rx.getId() for rx in promoter}:
            raise ValueError('Promoter conservation/closed switching not established')
        for rx in promoter:
            net = sum(x.getStoichiometry() for x in rx.getListOfProducts())-sum(x.getStoichiometry() for x in rx.getListOfReactants())
            if net != 0:
                raise ValueError('Promoter pool is not conserved')
        ag_bound = max(a,(a+i)*on/(on+off))
        rna_ceiling = max(rna,(basal+induced)*ag_bound/decay)
        parameter_usage = {key:[rx.getId() for rx in model.getListOfReactions() if key in symbols(rx.getKineticLaw().getMath())]
                           for key in [tc_prefix+'_1',tc_prefix+'_2',tl_prefix+'_1']}
        selected[gene] = {'source':item, 'RNA_stoichiometric_writers':RNA_writers, 'source_annotation_rows':annotations, 'source_Omics':omics[gene],
            'native_initial_nM': {name:model.getSpecies(name).getInitialConcentration() for name in ['ag_'+gene,'ig_'+gene,'m_'+gene,protein]},
            'Cytoplasm_litre':volume, 'promoter_reactions':[reaction_record(rx,model) for rx in promoter],
            'RNA_decay':reaction_record(model.getReaction('vTCd'+str(index)),model),
            'parameter_usage':parameter_usage, 'MANE_pair':reference, 'reference_records':reference_records,
            'MANE_provider_pair_comparison':pair, 'source_isoform_resolved':False,
            'exact_ORF_check_from_literal_sequences_performed':False,
            'bound':{'regulatory_factor':'H=(x+y)/(1+x+y), x=(ppERKnuc/K_ERK)^4,y=(pRSKnuc/K_RSK)^4;0<=H<=1',
                'promoter_pool_nM':a+i, 'initialized_active_promoter_bound_nM':ag_bound,
                'RNA_birth_global_closed_pool_ceiling_mol_s':(basal+induced)*(a+i)*volume*1e-9,
                'RNA_birth_initialized_ceiling_mol_s':(basal+induced)*ag_bound*volume*1e-9,
                'RNA_concentration_initialized_ceiling_nM':rna_ceiling,
                'protein_birth_initialized_ceiling_mol_s':ktl*rna_ceiling*volume*1e-9,
                'RNA_decay_half_life_minutes':math.log(2)/decay/60,
                'qualification':'Nonnegative native states; conserved effective promoter pool with constant switching; no physical DNA-count interpretation or promoter-clock correction.'}}
    selected['DUSP6']['downstream_source_scope'] = {
        'MKP3_dependent_pERK_dephosphorylation':[reaction_record(model.getReaction('vP'+str(i)),model) for i in [64,65,66]],
        'ppERK_to_pERK_lumped_step':reaction_record(model.getReaction('vP67'),model),
        'qualification':'vP67 is independent of MKP3. Do not infer complete enzyme-resolved DUSP6 dual-phosphatase feedback from the expression/ownership audit.'}
    run = Path('runs/pten_coupling_v2')
    manifest_path, summary_path = run/'manifest.json', run/'summary.json'
    manifest, accepted = json.loads(manifest_path.read_text()), json.loads(summary_path.read_text())
    if not accepted['passed_chemical_numerical_coupling_checks'] or manifest['inputs_sha256']['native_sbml']!=NATIVE_SHA256:
        raise ValueError('Accepted unchanged native reference traces required')
    snapshots.update({str(path):digest(path) for path in [manifest_path,summary_path]})
    rr = roadrunner.RoadRunner(native.read_text())
    ids, reaction_ids = list(rr.model.getFloatingSpeciesIds()), list(rr.model.getReactionIds())
    columns = [reaction_ids.index(rx) for _,rx,_ in regulated]
    replay, selected_direct_errors = {}, {gene:0. for gene in SELECTED}
    times_reference = None
    selected_existing_state_summaries = {gene:{} for gene in SELECTED}
    for condition in CONDITIONS:
        path = run/(condition+'.npz'); snapshots[str(path)] = digest(path)
        with np.load(path,allow_pickle=False) as trace:
            times, states, species = trace['times'],trace['concentrations'],trace['species'].tolist()
            if set(ids) != set(species[:-1]) or len(set(species))!=len(species):
                raise ValueError('Retained full native state identities differ')
            if times_reference is None:times_reference=times.copy()
            if not np.array_equal(times,times_reference):raise ValueError('Protocol time grids differ')
            for gene in SELECTED:
                RNA_values = states[:,species.index('m_'+gene)]
                selected_existing_state_summaries[gene][condition] = {
                    'RNA_minimum_nM':float(min(RNA_values)), 'RNA_maximum_nM':float(max(RNA_values)),
                    'RNA_final_nM':float(RNA_values[-1])}
            positions=[species.index(name) for name in ids]
            rates=[]
            for t,state in zip(times,states):
                rr.model.setTime(float(t));rr.model.setFloatingSpeciesConcentrations(state[positions])
                all_rates=np.asarray(rr.model.getReactionRates(),float)
                rates.append(all_rates[columns]*1e-9)
                for gene,(_,_,prefix,_,_,_,_) in SELECTED.items():
                    q=lambda name:state[species.index(name)]
                    x=(q('ppERKnuc')/model.getParameter(prefix+'_3').getValue())**model.getParameter(prefix+'_4').getValue()
                    y=(q('pRSKnuc')/model.getParameter(prefix+'_5').getValue())**model.getParameter(prefix+'_6').getValue()
                    direct=(model.getParameter(prefix+'_1').getValue()+model.getParameter(prefix+'_2').getValue()*(x+y)/(1+x+y))*q('ag_'+gene)*model.getCompartment('Cytoplasm').getSize()*1e-9
                    native_rate=all_rates[reaction_ids.index(selected[gene]['source']['transcription']['id'])]*1e-9
                    error=abs(direct-native_rate)/(1e-40+1e-12*abs(native_rate))
                    selected_direct_errors[gene]=max(selected_direct_errors[gene],float(error))
                    if native_rate > selected[gene]['bound']['RNA_birth_initialized_ceiling_mol_s']*(1+1e-12):
                        raise ValueError('Replayed rate exceeds the initialized continuous bound')
            replay[condition]=np.asarray(rates)
    sampled = {}
    for col,(gene,rx,rna) in enumerate(regulated):
        base,stim,tight=[replay[key][:,col] for key in CONDITIONS]
        difference=stim-base;where=int(np.argmax(abs(difference)))
        sampled[gene]={'reaction':rx,'RNA_compartment':model.getSpecies(rna).getCompartment(),
            'numeric_source_extent_times_1e_minus9_scope':'Physical local mol/s interpretation applies to audited cytoplasmic RNA boundaries only; nuclear reference RNA remains gated.',
            'initial_source_rate':float(stim[0]),'no_EGF_minimum':float(min(base)),'no_EGF_maximum':float(max(base)),
            'EGF_1nM_minimum':float(min(stim)),'EGF_1nM_maximum':float(max(stim)),
            'maximum_absolute_EGF_difference':float(max(abs(difference))),
            'time_of_maximum_recorded_difference_s':float(times_reference[where]),
            'signed_EGF_difference_at_that_time':float(difference[where]),
            'maximum_absolute_standard_tight_difference':float(max(abs(stim-tight)))}
    if any(error>1 for error in selected_direct_errors.values()):raise ValueError('Independent selected Hill-law replay disagrees')
    snapshots[str(Path(__file__).resolve())]=digest(__file__)
    if any(digest(path)!=sha for path,sha in snapshots.items()):raise ValueError('Read-only input/script changed')
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'native_model_sha256':NATIVE_SHA256,
        'SPARCED_commit':'c6aacb7ee7c961e1b6b21853c3360e844cc7b13d','source_receipts':receipts,'input_sha256':snapshots,
        'regulated_gene_count':len(inventory),'cytoplasmic_RNA_count':sum(x['RNA_compartment']=='Cytoplasm' for x in inventory),
        'inventory':inventory,'recommended_candidate':'DUSP6','backup_candidate':'SPRY2','selected_detailed':selected,
        'existing_native_protocol_rate_replay':sampled,'selected_existing_RNA_state_summaries':selected_existing_state_summaries,
        'independent_selected_Hill_formula_maximum_normalized_error':selected_direct_errors,
        'existing_trace_protocol':{'conditions':CONDITIONS,'duration_seconds':float(times_reference[-1]),'recorded_times':len(times_reference),'source_time_grid_sha256':hashlib.sha256(times_reference.tobytes()).hexdigest()},
        'integration_or_optimization_performed':False,'source_or_accepted_output_modified':False,
        'new_source_downloads':False,'experimental_validation':False,
        'environment':{key:importlib.metadata.version(key) for key in ['numpy','python-libsbml','libroadrunner']}}
    payload=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if len(payload.encode())>256*1024:raise ValueError('Compact receipt budget exceeded')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as handle:handle.write(payload)
    print(json.dumps({'output':str(args.output),'regulated_genes':len(inventory),'selected_replay':{gene:sampled[gene] for gene in SELECTED},'selected_direct_formula_errors':selected_direct_errors},indent=2))


if __name__=='__main__':main()
