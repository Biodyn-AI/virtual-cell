"""Static source-birth inventory: no engine, expression evaluation or repair."""
import collections
import csv
import hashlib
import io
import math
import re
import xml.etree.ElementTree as ET


def _tag(node):return node.tag.split('}')[-1]


def _child(node,name):
    return next((x for x in node if _tag(x)==name),None) if node is not None else None


def _indexed(nodes):
    rows={}
    for node in nodes:
        name=node.get('id')
        if not name or name in rows:raise ValueError('Unique source IDs required')
        rows[name]=node
    return rows


def _table(text):return list(csv.DictReader(io.StringIO(text),delimiter='\t'))


def canonical_law(math_node):
    """C14N2 XML, rewritten namespace prefixes and stripped text whitespace.

    No expression simplification, identifier replacement or numeric evaluation.
    """
    return ET.canonicalize(ET.tostring(math_node,encoding='unicode'),
        rewrite_prefixes=True,strip_text=True).encode('utf-8')


def build_registry(sbml,omics_tsv,species_tsv):
    root=ET.fromstring(sbml);model=_child(root,'model')
    if model is None:raise ValueError('Source model required')
    species=_indexed(_child(model,'listOfSpecies'))
    reactions=_indexed(_child(model,'listOfReactions'))
    compartments=list(_child(model,'listOfCompartments'))
    legend=[];codes={}
    for node in compartments:
        name=node.get('id');size=float(node.get('size','nan'))
        if name in codes or not name or not math.isfinite(size) or size<=0:
            raise ValueError('Unique positive source compartment sizes required')
        codes[name]=len(legend)
        legend.append({'id':name,'size':node.get('size'),'units':node.get('units'),
                       'constant':node.get('constant')})
    genes=[row['gene'] for row in _table(omics_tsv)]
    if not genes or len(genes)!=len(set(genes)) or any(not g for g in genes):
        raise ValueError('Ordered unique Omics gene rows required')
    inputs={}
    for row in _table(species_tsv):
        name=row['species']
        if name in inputs:raise ValueError('Duplicate input species')
        inputs[name]=row
    families={family:{int(match[1]):node for name,node in reactions.items()
              if (match:=re.fullmatch(family+r'(\d+)',name))} for family in ('vTC','vTL')}
    if set(families['vTC'])!=set(range(1,len(genes)+1)) or not set(families['vTL'])<=set(families['vTC']):
        raise ValueError('TC gene order and TL index subset required')
    digests={family:hashlib.sha256() for family in families}

    def birth(family,index):
        reaction=families[family][index];reactants=_child(reaction,'listOfReactants')
        products=_child(reaction,'listOfProducts')
        if (reaction.get('reversible')!='false' or (reactants is not None and len(reactants))
                or products is None or len(products)!=1):raise ValueError('Irreversible one-product birth required')
        reference=products[0];product=reference.get('species');node=species.get(product)
        if (node is None or float(reference.get('stoichiometry','1'))!=1
                or _child(reference,'stoichiometryMath') is not None
                or any(node.get(k,'false') in {'true','1'} for k in ('constant','boundaryCondition','hasOnlySubstanceUnits'))):
            raise ValueError('One dynamic concentration product with fixed stoichiometry1 required')
        law=_child(_child(reaction,'kineticLaw'),'math')
        if law is None:raise ValueError('Explicit source MathML required')
        names={(x.text or '').strip() for x in law.iter() if _tag(x)=='ci'}
        volumes=names&set(codes)
        if len(volumes)!=1:raise ValueError('Exactly one source compartment symbol required')
        body=canonical_law(law);identifier=reaction.get('id')
        digests[family].update((identifier+'\0'+str(len(body))+'\0').encode()+body)
        annotation=_child(node,'annotation')
        text=' '.join(annotation.itertext()).strip() if annotation is not None else ''
        return product,node.get('compartment'),next(iter(volumes)),names,text

    rows=[];writers=collections.defaultdict(list);ids=collections.defaultdict(list)
    disagreements=[];rna_annotations=[];rna_comp=collections.Counter();protein_comp=collections.Counter()
    mismatches=overrides=gated=annotated=0
    for index,gene in enumerate(genes,1):
        rna,comp,tc_volume,_,_=birth('vTC',index)
        if rna!='m_'+gene or rna not in inputs:raise ValueError('TC product and source RNA gene disagree')
        table=inputs[rna];input_comp=table['compartment'];ensembl=table.get('Annotation_ENSEMBL','')
        if table.get('Annotation_HGNC','')!=gene:
            rna_annotations.append([index,gene,table.get('Annotation_HGNC','')])
        for value in (comp,input_comp,tc_volume):
            if value not in codes:raise ValueError('Known source compartment required')
        rna_comp[comp]+=1;overrides+=comp!=input_comp
        if ensembl:ids[ensembl].append(gene)
        product=product_comp=tl_volume=gate=None
        if index in families['vTL']:
            product,product_comp,tl_volume,names,annotation=birth('vTL',index)
            if {name for name in names if name.startswith('m_')}!={rna}:
                raise ValueError('TL must reference its own source RNA only')
            if product_comp not in codes:raise ValueError('Known product compartment required')
            gate=int('EIF4E' in names);gated+=gate;annotated+=bool(annotation)
            protein_comp[product_comp]+=1;mismatches+=tl_volume!=product_comp;writers[product].append(index)
            if gene not in re.findall(r'[A-Za-z][A-Za-z0-9_]*',annotation):
                disagreements.append([index,gene,product,annotation])
        rows.append([gene,ensembl,product,codes[comp],codes[input_comp],codes[tc_volume],
            None if product_comp is None else codes[product_comp],
            None if tl_volume is None else codes[tl_volume],gate])
    tc_count=len(families['vTC']);tl_count=len(families['vTL'])
    return {'columns':['gene','input_RNA_ENSEMBL','protein','rna_compartment','input_rna_compartment',
            'TC_extent_compartment','protein_compartment','TL_extent_compartment','EIF4E_dependency'],
        'rows':rows,'compartments':legend,
        'identity_templates':{'index':'one-based row','RNA':'m_{gene}','TC':'vTC{index}',
            'TL':'vTL{index} only if protein nonnull'},
        'birth_contract':{'reactants':0,'product_stoichiometry':1,'counter_extent_per_birth':1,
            'counter_or_stock_writer_created':False},
        'model_units':{k:model.get(k) for k in ('timeUnits','substanceUnits','volumeUnits','extentUnits')},
        'counts':{'transcription':tc_count,'translation':tl_count,'unique_protein_stocks':len(writers),
            'shared_protein_stocks':sum(len(v)>1 for v in writers.values()),
            'shared_stock_writers':sum(len(v) for v in writers.values() if len(v)>1),
            'RNA_compartments':dict(rna_comp),'protein_compartments':dict(protein_comp),
            'TL_extent_destination_mismatches':mismatches,'RNA_compartment_overrides':overrides,
            'TL_EIF4E_dependency':gated,'TL_without_EIF4E':tl_count-gated,
            'annotated_TL_products':annotated,'literal_gene_annotation_matches':tl_count-len(disagreements)},
        'missing_translation_indices':sorted(set(families['vTC'])-set(families['vTL'])),
        'shared_stock_writers':{k:v for k,v in writers.items() if len(v)>1},
        'input_gene_id_collisions':{k:v for k,v in ids.items() if len(v)>1},
        'literal_annotation_disagreements':disagreements,
        'input_RNA_HGNC_disagreements':rna_annotations,
        'preexisting_identity_review':{g:issue for g,issue in {
            'CDH1':'CDH1/FZR1 activity-identity quarantine; no relabeling',
            'CDK6':'Copied gene ID selects CDKN1A; no repair',
            'EGFRvIII':'Reference-gene sequence does not establish deletion variant'}.items() if g in genes},
        'law_family_sha256':{k:v.hexdigest() for k,v in digests.items()}}
