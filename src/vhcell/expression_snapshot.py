"""Literal birth-law arithmetic on saved states; no dynamics or cost assignment."""
from collections import Counter
import hashlib
import math
import re
import xml.etree.ElementTree as ET

import numpy as np

from vhcell.expression_registry import canonical_law

LEGACY_GENES=('PTEN','DUSP6','SPRY2','PIK3C2A')
ELIGIBLE_INDICES=(34,37,40,41,42,43,47,50,52,53,54,55,58,59,60,61,63,68,69,70,
    81,88,92,101,102,105,106,107,108,109,110,115,118,119,120,123,124,131,136,140)
FLAG_BITS={'arithmetic_error':1,'nonfinite_rate':2,'negative_rate':4,'negative_state_input':8}
IDENTITY_LIMITS=('Single cached MANE reference pair, not source-cell isoform assignment or a new CDS proof. '
    'No processing yield, currency cost, new counter, quadrature, continuous envelope or physical feedback.')


def tag(node):return node.tag.rsplit('}',1)[-1]
def child(node,name):return next((x for x in node if tag(x)==name),None)


def eligible_owners(registry,mane):
    """Join both reference accessions from one exact retained MANE summary row."""
    columns=registry['columns'];rows=[dict(zip(columns,row)) for row in registry['rows']]
    genes=[r['gene'] for r in rows]
    if len(genes)!=len(set(genes)):raise ValueError('Unique registry genes required')
    compartments={c['id']:i for i,c in enumerate(registry['compartments'])}
    cyto=compartments['Cytoplasm'];writers=Counter(r['protein'] for r in rows if r['protein'])
    entries={e['gene']:e for e in mane['gene_entries']}
    summaries={e['summary_record_index']:e for e in mane['selected_summary_rows']}
    if len(entries)!=len(mane['gene_entries']) or len(summaries)!=len(mane['selected_summary_rows']):
        raise ValueError('Unique MANE gene and row identities required')
    sequences={}
    for records in mane['selected_fasta_records'].values():
        for record in records:
            if record['provider']=='RefSeq':
                accession=record['accession']
                if accession in sequences:raise ValueError('Duplicate RefSeq sequence')
                sequences[accession]=record
    quarantined=set(registry.get('preexisting_identity_review',{}))
    annotation_conflicts={row[1] for row in registry['literal_annotation_disagreements']}
    owners=[]
    for index,row in enumerate(rows,1):
        gene=row['gene'];protein=row['protein']
        if (not protein or writers[protein]!=1 or gene in quarantined|annotation_conflicts
                or any(row[k]!=cyto for k in ('rna_compartment','TC_extent_compartment',
                    'protein_compartment','TL_extent_compartment'))):continue
        entry=entries[gene];candidates=entry['summary_candidates']
        if len(candidates)!=1 or entry['status']!='MANE_reference_candidates_SPARCED_isoform_unresolved':continue
        reference=summaries[candidates[0]]
        if (reference['symbol']!=gene or reference['Ensembl_Gene'].split('.')[0]
                !=row['input_RNA_ENSEMBL'].split('.')[0]):raise ValueError('Registry/MANE gene identity conflict')
        pair=[]
        for key,kind,alphabet in [('RefSeq_nuc','rna','ACGT'),('RefSeq_prot','protein','ACDEFGHIKLMNPQRSTVWY')]:
            accession=reference[key];sequence=sequences[accession];composition=sequence['composition']
            counts=composition['character_counts']
            if (sequence['kind']!=kind or not set(counts)<=set(alphabet)
                    or any(type(n) is not int or n<0 for n in counts.values())
                    or sum(counts.values())!=composition['length'] or composition['length']<=0
                    or not re.fullmatch('[0-9a-f]{64}',composition['sha256_normalized'])):
                raise ValueError('Canonical counted reference composition required')
            pair.append({'accession':accession,'length':composition['length'],
                         'sha256':composition['sha256_normalized']})
        owners.append({'index':index,'gene':gene,'protein':protein,
            'MANE_summary_record_index':candidates[0],'MANE_status':reference['MANE_status'],
            'RNA':pair[0],'protein_reference':pair[1]})
    return owners


def event_orders(registry,owners):
    """All TC then all present TL; selected order preserves the accepted eight."""
    legend=registry['compartments'];all_events=[]
    for family,kind in [('vTC','RNA'),('vTL','protein')]:
        for index,row in enumerate(registry['rows'],1):
            fields=dict(zip(registry['columns'],row));gene=fields['gene']
            if family=='vTL' and fields['protein'] is None:continue
            all_events.append({'name':gene+'_'+kind,'reaction':family+str(index),'gene':gene,
                'product':'m_'+gene if kind=='RNA' else fields['protein'],
                'extent_compartment':legend[fields['TC_extent_compartment' if kind=='RNA' else 'TL_extent_compartment']]['id'],
                'product_compartment':legend[fields['rna_compartment' if kind=='RNA' else 'protein_compartment']]['id']})
    lookup={e['name']:e for e in all_events};by_gene={o['gene']:o for o in owners}
    if len(lookup)!=len(all_events) or not set(LEGACY_GENES)<=set(by_gene):
        raise ValueError('Unique events and accepted four owners required')
    selected_genes=[*LEGACY_GENES,*[o['gene'] for o in owners if o['gene'] not in LEGACY_GENES]]
    selected=[lookup[g+'_'+kind] for g in selected_genes for kind in ('RNA','protein')]
    return all_events,selected


def compile_births(xml,registry,events):
    """Inspect the pinned source grammar/identifiers without evaluating a law."""
    model=child(ET.fromstring(xml),'model')
    if model is None or model.get('timeUnits')!='second':raise ValueError('Source second clock required')
    if any(len(child(model,n) or []) for n in ('listOfRules','listOfEvents','listOfInitialAssignments','listOfFunctionDefinitions')):
        raise ValueError('This source contract has no rules/events/initial assignments/functions')
    species=[n.get('id') for n in child(model,'listOfSpecies')]
    constants={n.get('id'):float(n.get('value')) for n in child(model,'listOfParameters')}
    compartments={n.get('id'):float(n.get('size')) for n in child(model,'listOfCompartments')}
    if any(n.get('constant','true')!='true' for group in ('listOfParameters','listOfCompartments')
            for n in child(model,group)):
        raise ValueError('Fixed source parameters and compartment sizes required')
    if (len(species)!=len(set(species)) or len(constants)!=len(child(model,'listOfParameters'))
            or set(species)&(set(constants)|set(compartments)) or set(constants)&set(compartments)
            or not all(math.isfinite(v) for v in constants.values())
            or not all(math.isfinite(v) and v>0 for v in compartments.values())):
        raise ValueError('Unique finite source symbols required')
    reactions={n.get('id'):n for n in child(model,'listOfReactions')};laws=[];dependencies=[]
    digests={f:hashlib.sha256() for f in ('vTC','vTL')};known=set(species)|set(constants)|set(compartments)
    for event in events:
        reaction=reactions[event['reaction']];products=child(reaction,'listOfProducts')
        if (reaction.get('reversible')!='false' or len(child(reaction,'listOfReactants') or [])
                or products is None or len(products)!=1 or products[0].get('species')!=event['product']
                or float(products[0].get('stoichiometry','1'))!=1 or len(products[0])):
            raise ValueError('Literal irreversible one-product birth required')
        law=child(child(reaction,'kineticLaw'),'math')
        if law is None:raise ValueError('Explicit literal birth law required')
        names={(n.text or '').strip() for n in law.iter() if tag(n)=='ci'}
        allowed={'math','apply','cn','ci','sep','plus','times','minus','divide','power'}
        if (any(tag(n) not in allowed for n in law.iter()) or not names<=known
                or names&set(compartments)!={event['extent_compartment']}):
            raise ValueError('Unsupported or changed source arithmetic/extent compartment')
        body=canonical_law(law);family='vTC' if event['reaction'].startswith('vTC') else 'vTL'
        digests[family].update((event['reaction']+'\0'+str(len(body))+'\0').encode()+body)
        laws.append(law);dependencies.append(names&set(species))
    if {k:v.hexdigest() for k,v in digests.items()}!=registry['law_family_sha256']:
        raise ValueError('Pinned literal law-family digest changed')
    return {'species':species,'constants':constants|compartments,'laws':laws,'dependencies':dependencies}


def replay(compiled,names,values,conditions,calculate):
    """Keep every signed scalar; individual domain errors become flagged NaNs."""
    values=np.asarray(values)
    if (len(names)!=len(set(names)) or set(names)!=set(compiled['species']) or values.ndim!=3
            or values.shape[0]!=len(conditions) or values.shape[2]!=len(names)
            or not np.isfinite(values).all()):raise ValueError('Complete finite saved native coordinates required')
    rates=np.full((*values.shape[:2],len(compiled['laws'])),np.nan,dtype='<f8')
    flags=np.zeros(rates.shape,dtype=np.uint8);errors=[]
    for case,(condition,trace) in enumerate(zip(conditions,values)):
        if type(condition['transcription_off']) is not bool:raise ValueError('Literal TCoff flag required')
        parameters=dict(compiled['constants'])
        if condition['transcription_off']:
            if not {'k2788_1','k2788_2'}<=parameters.keys():raise ValueError('Both source TCoff parameters required')
            parameters.update(k2788_1=0.,k2788_2=0.)
        for time,row in enumerate(trace):
            environment=parameters|dict(zip(names,map(float,row)))
            for column,law in enumerate(compiled['laws']):
                if any(environment[n]<0 for n in compiled['dependencies'][column]):flags[case,time,column]|=8
                try:rate=float(calculate(law,environment.__getitem__))*1e-9
                except (ArithmeticError,ValueError,TypeError,KeyError) as error:
                    flags[case,time,column]|=1;rate=math.nan
                    errors.append([case,time,column,type(error).__name__])
                rates[case,time,column]=rate
                if not math.isfinite(rate):flags[case,time,column]|=2
                elif rate<0:flags[case,time,column]|=4
    return rates,flags,errors


def assess(rates,flags,selected_indices):
    rates=np.asarray(rates);flags=np.asarray(flags);selected=rates[:,:,selected_indices]
    if rates.shape!=flags.shape or rates.ndim!=3 or flags.dtype!=np.dtype('uint8'):
        raise ValueError('Rates/flags shape and uint8 binding required')
    finite=np.isfinite(rates);negative=finite&(rates<0)
    if not np.array_equal((flags&2)!=0,~finite) or not np.array_equal((flags&4)!=0,negative):
        raise ValueError('Every nonfinite/negative rate must have its diagnostic flag')
    selected_ok=bool(np.isfinite(selected).all() and np.all(selected>=0))
    selected_domain_ok=bool(not np.any(flags[:,:,selected_indices]&8))
    arithmetic_ok=bool(not np.any(flags&3))
    return {'passed':arithmetic_ok and selected_ok and selected_domain_ok,'arithmetic_finite_gate':arithmetic_ok,
        'selected_input_domain_gate':selected_domain_ok,
        'selected_nonnegative_gate':selected_ok,'scalar_values':int(rates.size),
        'arithmetic_error_cells':int(np.count_nonzero(flags&1)),
        'nonfinite_cells':int(np.count_nonzero(~finite)),'negative_cells':int(np.count_nonzero(negative)),
        'negative_state_input_cells':int(np.count_nonzero(flags&8)),
        'negative_counts_by_event':negative.sum(axis=(0,1)).tolist(),
        'nonfinite_counts_by_event':(~finite).sum(axis=(0,1)).tolist(),
        'selected_negative_cells':int(np.count_nonzero(selected<0)),
        'minimum_finite_rate':float(rates[finite].min()) if finite.any() else None}
