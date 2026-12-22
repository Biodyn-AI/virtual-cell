"""Study 865. Static human GO process memberships and signed process roles."""
from collections import Counter, defaultdict
import csv
from graphlib import TopologicalSorter
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy import sparse

from scripts import systems_cell_profiles as axis


PLAN = '2576ab358f5e51e355076838b1143dada86252b8dd41ec71bff1eb9138cba774'
READER = '042d8a1262f1fb73263564dc9ca810e5b4f239041af30802dd2abe83acc4ccbb'
OBO,GAF = 'go-basic.obo','HUMAN-uniprot.gaf.gz'
PINS = {OBO:'b08d45b268b8c24ccb2513dbbbc7d4df9f6521c099b413f79eb31e06e0fa3bcc',
        GAF:'a0afba19dfb1f8fa996bc1bdcd61fd0c9bd4cf0d2bf2509d09ac86993c0e70a2'}
RELEASE = 'https://release.geneontology.org/2026-08-05/'
VERSION = '2026-07-26'
ROOT = 'GO:0008150'
BLOCK = re.compile(r'\b(host|interspecies|pathogen|infect|microb|bacter|fung|parasit|toxin|viral|virus|virion)',re.I)
SIGNED = {'positively_regulates':1,'negatively_regulates':-1}
EVIDENCE = {'EXP','IDA','IPI','IMP','IGI','TAS','IC'}
EXCLUDE = {'PMID:'+x for x in ('26464442','22977182','25278152','36207580','41054517','20133671')}


def require(ok,where):
    if not ok:
        raise ValueError(f'Study 865 mismatch in {where}')


class Graph:
    """Only membership relations are transitive. Signed roles pass through is_a alone."""
    def __init__(self,text):
        require('data-version: releases/'+VERSION in text.split('\n\n',1)[0].splitlines(),'ontology date')
        self.names,self.is_a,self.part,self.signed = {},{},{},{}
        dependencies = {}
        for stanza in text.split('\n\n'):
            lines = stanza.splitlines()
            if (not lines or lines[0]!='[Term]' or 'namespace: biological_process' not in lines
                    or 'is_obsolete: true' in lines):
                continue
            fields = defaultdict(list)
            for item in lines[1:]:
                key,value = item.split(': ',1)
                fields[key].append(value)
            term, = fields['id']
            name, = fields['name']
            require(term not in self.names and re.fullmatch('GO:[0-9]{7}',term) and name,'unique GO terms')
            self.names[term] = name
            self.is_a[term] = {value.split()[0] for value in fields['is_a']}
            self.part[term],self.signed[term] = set(),set()
            dependencies[term] = self.is_a[term].copy()
            for item in fields['relationship']:
                kind,target = item.split()[:2]
                dependencies[term].add(target)
                if kind=='part_of':
                    self.part[term].add(target)
                elif kind in SIGNED:
                    if target!=ROOT:
                        self.signed[term].add((target,SIGNED[kind]))
                else:
                    require(kind=='regulates','unsupported relation')
        require(ROOT in dependencies and all(p<=dependencies.keys() for p in dependencies.values()),'parents')
        self.order = list(TopologicalSorter(dependencies).static_order())
        self.blocked = {'GO:0044419','GO:0009607'}
        self.anc,self.roles = {ROOT:set()},{ROOT:set()}
        for t in self.order:
            if t==ROOT:
                continue
            if BLOCK.search(self.names[t]) or dependencies[t]&self.blocked:
                self.blocked.add(t)
                continue
            self.anc[t] = {t}.union(*(self.anc[p] for p in self.is_a[t]|self.part[t]))
            self.roles[t] = self.signed[t].union(*(self.roles[p] for p in self.is_a[t]))


def proteins(stream,genes):
    rows = sorted((row['symbol'],row['hgnc_id'],row['uniprot_ids'].split('|'))
                  for row in csv.DictReader(stream,delimiter='\t')
                  if row['status']=='Approved' and row['locus_group']=='protein-coding gene')
    require([name for name,_,_ in rows]==list(genes) and len({h for _,h,_ in rows})==len(rows)
            and len(set(genes))==len(rows),'coding axis')
    lookup = defaultdict(set)
    for i,(name,_,ids) in enumerate(rows):
        for acc in ids:
            if acc:
                lookup[acc].add((i,name))
    return {k:next(iter(v)) for k,v in lookup.items() if len(v)==1}


def annotations(stream,graph,lookup):
    status,evidence = Counter(),Counter()
    positives,negatives = set(),defaultdict(set)
    headers = set()
    for line in stream:
        if line.startswith('!'):
            headers.add(line.rstrip())
            continue
        row = line.rstrip('\r\n').split('\t')
        require(len(row)==17,'GAF width')
        db,acc,name,relation,term,reference,code,_,aspect,_,_,product,taxon,_,_,context,form = row
        if aspect!='P':
            why = 'other_aspect'
        elif db!='UniProtKB' or taxon!='taxon:9606' or product!='protein':
            why = 'source_or_taxon'
        # This GAF also repeats the unqualified accession in the product-form field.
        elif context or (form and form!='UniProtKB:'+acc):
            why = 'context_or_form'
        elif EXCLUDE.intersection(reference.split('|')):
            why = 'reference'
        elif relation not in ('involved_in','NOT|involved_in') or code not in EVIDENCE:
            why = 'evidence_or_relation'
        elif term in graph.blocked:
            why = 'blocked'
        elif term==ROOT or term not in graph.names:
            why = 'not_live_specific_BP'
        elif acc not in lookup:
            why = 'not_unique_coding_accession'
        elif name!=lookup[acc][1]:
            why = 'symbol_conflict'
        elif relation=='NOT|involved_in':
            why = 'negated'
            negatives[lookup[acc][0]].add(term)
        else:
            why = 'positive'
            positives.add((lookup[acc][0],term))
            evidence[code] += 1
        status[why] += 1
    require({'!gaf-version: 2.2','!generated-by: UniProt',
             '!go-version: http://purl.obolibrary.org/obo/go/releases/'+VERSION+'/extensions/go-plus.ofn'}<=headers,
            'GAF release')
    direct = {(i,t) for i,t in positives if not graph.anc[t]&negatives.get(i,set())}
    stats = dict(rows=sum(status.values()),status=status,positive_evidence=evidence,
                 repeated_positive=status['positive']-len(positives),vetoed=len(positives)-len(direct))
    return direct,stats


def build(graph,direct,n):
    """Deduplicate before sparse assembly. Opposing signed roles leave no entry."""
    process = {(i,k) for i,t in direct for k in graph.anc[t]}
    signs = {1:set(),-1:set()}
    for i,t in direct:
        for target,sign in graph.roles[t]:
            signs[sign].add((i,target))
    conflicts = signs[1]&signs[-1]
    pos,neg = signs[1]-conflicts,signs[-1]-conflicts
    terms = sorted({t for pairs in (process,pos,neg) for _,t in pairs})
    index = {t:j for j,t in enumerate(terms)}

    def binary(pairs):
        rows = np.fromiter((i for i,_ in pairs),np.int32)
        cols = np.fromiter((index[t] for _,t in pairs),np.int32)
        return sparse.csr_matrix((np.ones(len(rows),np.int8),(rows,cols)),shape=(n,len(terms)))

    layers = dict(direct=binary(direct),process=binary(process),regulation=binary(pos)-binary(neg))
    return terms,layers,len(conflicts)


def verify(graph,direct,terms,layers):
    """Replay upward from gene sets instead of looking up each term's ancestors."""
    exact,membership,subtypes = (defaultdict(set) for _ in range(3))
    pos,neg = defaultdict(set),defaultdict(set)
    for i,t in direct:
        for bucket in (exact,membership,subtypes):
            bucket[t].add(i)
    for t in reversed(graph.order):
        if t==ROOT or t in graph.blocked:
            continue
        for parent in graph.is_a[t]:
            subtypes[parent].update(subtypes[t])
        for parent in graph.is_a[t]|graph.part[t]:
            membership[parent].update(membership[t])
        for k,sign in graph.signed[t]:
            (pos if sign>0 else neg)[k].update(subtypes[t])
    expected = sorted(t for t in graph.names if t!=ROOT and (membership[t] or pos[t]^neg[t]))
    require(expected==terms,'column union')
    for key,layer in layers.items():
        require(layer.format=='csr' and layer.dtype==np.int8 and layer.has_canonical_format
                and layer.shape[1]==len(terms) and set(layer.data)<=({1,-1} if key=='regulation' else {1}),
                'sparse matrix')
        cols = layer.tocsc()
        for j,t in enumerate(terms):
            a,b = cols.indptr[j:j+2]
            ix,signs = cols.indices[a:b],cols.data[a:b]
            if key=='regulation':
                require(set(ix[signs>0])==pos[t]-neg[t] and set(ix[signs<0])==neg[t]-pos[t],'signed layer')
            else:
                require(set(ix)==(exact if key=='direct' else membership)[t],key)


def issue(root):
    code = {k:axis.digest(axis.REPO/k) for k in ('scripts/systems_gene_program_map.py',
                                                'tests/test_systems_gene_program_map.py')}
    inputs = {root/'source'/name:pin for name,pin in PINS.items()}
    inputs.update({root.parent/k:pin for k,pin in axis.SOURCES.items()})
    inputs.update({axis.REPO/k:pin for k,pin in code.items()})
    inputs.update({root/'plan.md':PLAN,axis.REPO/'docs/repeat_systems_gene_program_map_plan.md':PLAN,
                   Path(axis.__file__):READER})

    def check():
        for path,pin in inputs.items():
            require(axis.digest(path)==pin,path.name)

    axis.ready()
    check()
    with np.load(root.parent/axis.CONTEXT,allow_pickle=False) as table:
        genes = table['genes']
    require(genes.shape==(19301,),'gene count')
    with (root.parent/axis.HGNC).open(encoding='utf-8') as stream:
        lookup = proteins(stream,genes)
    graph = Graph((root/'source'/OBO).read_text(encoding='utf-8'))
    with gzip.open(root/'source'/GAF,'rt',encoding='utf-8') as stream:
        direct,stats = annotations(stream,graph,lookup)
    axis.ready()
    terms,layers,conflicts = build(graph,direct,len(genes))
    verify(graph,direct,terms,layers)
    require(min(m.nnz for m in layers.values())>0,'empty map')
    check()
    folder = root/'issued'
    folder.mkdir()
    fields = dict(genes=genes,process_ids=np.asarray(terms),process_names=np.array([graph.names[t] for t in terms]))
    with (folder/'metadata.npz').open('xb') as stream:
        np.savez_compressed(stream,**fields)
    with np.load(folder/'metadata.npz',allow_pickle=False) as table:
        require(set(table.files)==set(fields),'metadata keys')
        for k,v in fields.items():
            np.testing.assert_array_equal(table[k],v)
    summaries = {}
    for key,matrix in layers.items():
        path = folder/(key+'.npz')
        sparse.save_npz(path,matrix)
        saved = sparse.load_npz(path)
        require(saved.has_canonical_format and saved.format=='csr' and saved.dtype==np.int8
                and saved.shape==(len(genes),len(terms)) and (saved!=matrix).nnz==0,'matrix write')
        sizes = np.bincount(saved.indices,minlength=len(terms))
        summaries[key] = dict(entries=matrix.nnz,positive=int((matrix.data>0).sum()),
                              negative=int((matrix.data<0).sum()),genes=int((np.diff(matrix.indptr)>0).sum()),
                              terms=int((sizes>0).sum()),terms_2_to_300=int(((sizes>=2)&(sizes<=300)).sum()))
    files = {k+'.npz':axis.digest(folder/(k+'.npz')) for k in [*layers,'metadata']}
    receipt = dict(study=865,plan=PLAN,code=code,reader=READER,prior=axis.SOURCES,files=files,
                   source='Gene Ontology Consortium',release='2026-08-05',ontology=VERSION,
                   doi='https://doi.org/10.5281/zenodo.21844811',license='CC BY 4.0',
                   terms='https://geneontology.org/docs/go-citation-policy/',
                   urls={GAF:RELEASE+'annotations/gaf/'+GAF,OBO:RELEASE+'ontology/'+OBO},
                   source_sha256=PINS,accessed='2026-12-19',excluded_references=sorted(EXCLUDE),
                   evidence=sorted(EVIDENCE),unique_accessions=len(lookup),live_BP=len(graph.names),
                   blocked_BP=len(graph.blocked&graph.names.keys()),gaf=stats,conflicting_signs=conflicts,
                   genes=len(genes),columns=len(terms),layers=summaries,replayed=True)
    path = folder/'issued.json'
    with path.open('x') as stream:
        print(json.dumps(receipt,sort_keys=True,allow_nan=False,indent=2),file=stream)
    print(axis.digest(path),summaries)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
