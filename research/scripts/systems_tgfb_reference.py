"""Study 652. Prepare independent, RNA-only TGFβ1 inputs on the complete coding axis."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from scripts.systems_protein_reference import require, sha, write_json

ROOT=Path(__file__).resolve().parents[1]
PLAN='96c3caf903e1b143965fa2896dd22c2168c9410be963636f35d1993f2b01d0be'
HGNC='40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea'
AXIS='28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264'
BOSTON='12fdccfbcae5b2de688126402141357bc3ca204619ba55ab2ea49616816c95a0'
EV1='69eaa9e3805582ac0496e1d901a29d73f52c18955483cccf62dd97cbd62eb4fe'
TIMES=('0.08h','1h','12h','24h','48h','72h','96h')
CODE=('docs/systems_tgfb_reference_plan.md','scripts/systems_tgfb_reference.py',
      'scripts/systems_protein_reference.py','tests/test_systems_tgfb_reference.py')


def catalog(records):
    """Use the complete approved namespace to guard against previous-name collisions."""
    current,coding=set(),set()
    previous,entrez=defaultdict(set),defaultdict(set)
    for r in records:
        if r['status']!='Approved':
            continue
        gene=r['symbol']
        current.add(gene)
        if r['locus_group']=='protein-coding gene':
            coding.add(gene)
        for label in r['prev_symbol'].split('|'):
            if label:
                previous[label].add(gene)
        if r['entrez_id']:
            entrez[r['entrez_id']].add(gene)
    def unique(groups):
        return {key:next(iter(group)) for key,group in groups.items()
                if len(group)==1 and group<=coding}
    aliases={k:v for k,v in unique(previous).items() if k not in current}
    return np.array(sorted(coding)),{**aliases,**{g:g for g in coding}},unique(entrez)


def axis(analyses):
    hgnc=analyses/'2026-12-18-systems-cell/sources/hgnc_complete_set.txt'
    atlas=analyses/'2026-12-18-systems-atlas/issued/metadata.npz'
    require(sha(hgnc)==HGNC and sha(atlas)==AXIS,'Unexpected reference axis')
    with hgnc.open() as stream:
        genes,symbols,ids=catalog(csv.DictReader(stream,delimiter='\t'))
    with np.load(atlas,allow_pickle=False) as f:
        require(len(genes)==19301 and np.array_equal(f['genes'],genes),'Coding roster differs')
    return genes,symbols,ids


def align(genes,mapping,rows,width=None):
    """Reject duplicate assignments even when the duplicated effects agree."""
    dimensions=(len(genes),) if width is None else (len(genes),width)
    values=np.full(dimensions,np.nan)
    positions={gene:i for i,gene in enumerate(genes)}
    counts=Counter()
    for feature,effect in rows:
        gene=mapping.get(feature)
        if gene is None:
            continue
        counts[gene]+=1
        if counts[gene]==1 and np.isfinite(effect).all():
            values[positions[gene]]=effect
        else:
            values[positions[gene]]=np.nan
    return values


def boston_rna(rows):
    annotations={}
    for fields in rows:
        if not fields:
            continue
        if fields[0] in ('!Sample_title','!Sample_geo_accession'):
            annotations[fields[0]]=fields[1:]
        if fields[0]=='ID_REF':
            break
    else:
        raise ValueError('Missing Boston matrix')
    expected=[f'GSM{i}' for i in range(5825078,5825088)]
    require(annotations['!Sample_geo_accession']==fields[1:]==expected and
            annotations['!Sample_title'][:3]==['Untreated_Control','TGF_4_hours','TGF_day_1'],
            'Unexpected Boston RNA order')
    for fields in rows:
        if fields==['!series_matrix_table_end']:
            return
        if re.fullmatch('[0-9]+_at',fields[0]):
            yield fields[0][:-3],float(fields[3])-float(fields[1])
    raise ValueError('Incomplete series matrix')


def strings(book):
    texts=[]
    with book.open('xl/sharedStrings.xml') as f:
        for _,item in ET.iterparse(f,events=['end']):
            if item.tag.split('}')[-1]=='si':
                texts.append(''.join(t.text or '' for t in item.findall('.//{*}t')))
                item.clear()
    return texts


def fragments(stream):
    """Keep row bodies opaque until an explicit modality decision."""
    tail=b''
    while chunk:=stream.read(1<<16):
        *rows,tail=(tail+chunk).split(b'</row>')
        yield from rows
        require(len(tail)<1<<20,'Oversized XML row')


def embl(workbook,kind):
    """Select modality and time before accessing column D. Never parse column E."""
    allowed={'rna':{'rna','transcriptomics'},'protein':{'proteomics','proteome'}}
    require(kind in allowed,'Unregistered modality')
    codes=set()
    features={t:Counter() for t in TIMES}
    selected=[]
    with ZipFile(workbook) as book:
        words=strings(book)
        labels={str(i).encode() for i,w in enumerate(words) if w.lower() in allowed[kind]}
        require(bool(labels),'Missing modality vocabulary')
        with book.open('xl/worksheets/sheet2.xml') as f:
            rows=fragments(f)
            fields=[re.compile(rb'<c r="'+k+rb'[0-9]+"[^>]*><v>([^<>]*)</v>') for k in b'A B C D E'.split()]
            a,b,c,d,_=fields
            header=next(rows)
            require([words[int(col.search(header)[1])] for col in fields]
                    ==['modality','feature_id','time','logFC','adj.P.Val'],'Changed EV1 layout')
            for row in rows:
                modality=a.search(row)[1]
                if modality not in labels:
                    continue
                codes.add(modality)
                t=words[int(c.search(row)[1])].lower().replace(' ','')
                if t=='5min':
                    t='0.08h'
                require(t in features,'Unexpected EV1 time')
                feature=words[int(b.search(row)[1])].strip()
                features[t][feature]+=1
                if t=='24h':
                    value=d.search(row)
                    if value:
                        tag=value[0].split(b'>',1)[0]
                        require(b' t="' not in tag or b' t="n"' in tag,'Non-numeric logFC cell')
                    selected.append((feature,float(value[1]) if value else np.nan))
    require(len(codes)==1 and selected and all(v==features['24h'] for v in features.values()),
            'Ambiguous modality or inconsistent feature set')
    return selected


def input_guard(workbook):
    permitted=os.path.abspath(workbook)
    def audit(event,args):
        if event=='open' and isinstance(args[0],(bytes,str)):
            path=os.path.abspath(os.fsdecode(args[0]))
            if ('/score_only/' in path or 'whole-cell-proteome' in path
                    or 'proteinGroups_XX' in path or path.endswith('.xlsx') and path!=permitted):
                raise PermissionError(path)
    return audit


def packet(out,genes,values):
    require(values.shape==(19301,) and np.isfinite(values).sum()>=1000,'RNA coverage gate')
    content=dict(genes=genes,minutes=np.array([1440]),log2fc=values[:,None],
                 valid=np.isfinite(values[:,None]))
    with out.open('xb') as f:
        np.savez_compressed(f,**content)
    with np.load(out,allow_pickle=False) as saved:
        require(set(saved.files)==set(content),'Unexpected output slots')
        for k,v in content.items():
            np.testing.assert_array_equal(saved[k],v)
    return sha(out)


def issue(analyses,study,site):
    source=study/'private/EMBL_EV1.xlsx'
    sys.addaudithook(input_guard(source))
    code={k:sha(ROOT/k) for k in CODE}
    require(code[CODE[0]]==PLAN,'Protocol changed')
    genes,symbols,ids=axis(analyses)
    if site=='Boston':
        source=analyses/'2026-11-30-smad-transfer-v2/donors/GSE193985_series_matrix.txt.gz'
        pin=BOSTON
        require(sha(source)==pin,'Changed Boston RNA')
        with gzip.open(source,'rt') as f:
            values=align(genes,ids,boston_rna(csv.reader(f,delimiter='\t')))
        info=dict(cell='MCF10A',source='GSE193985',treatment='GSM5825080',control='GSM5825078',
                  assay='HuGene-2_0 RMA log2 treated minus untreated',replicates=[1,1],
                  matching='Concurrent harvest split into assay aliquots, no unique array-to-plex mapping')
    elif site=='EMBL':
        pin=EV1
        require(sha(source)==pin,'Changed EV1 workbook')
        values=align(genes,symbols,embl(source,'rna'))
        info=dict(cell='Kidney PDGFRbeta-positive mesenchymal',source='E-MTAB-14521 / Dataset EV1',
                  treatment='TGF_24h',control='ctrl_24h',assay='limma log2 TMM CPM contrast',
                  replicates=[3,2],exclusion='Control A excluded upstream for experimental problems',
                  matching='Concurrent culture contrast, no cross-assay pairing presumed')
    else:
        raise ValueError('Unregistered program')
    require(sha(source)==pin and all(sha(ROOT/k)==v for k,v in code.items()),'Source changed')
    output=study/'inputs'
    output.mkdir(exist_ok=True)
    artifact=output/(site+'.npz')
    receipt=dict(study=652,site=site,minutes=[1440],ligand='TGFbeta1',ng_ml=10,
                 design=info,source_sha256=pin,hgnc=HGNC,atlas=AXIS,code=code,
                 genes=len(genes),rna_available=int(np.isfinite(values).sum()),
                 files={artifact.name:packet(artifact,genes,values)})
    target=output/(site+'.json')
    write_json(target,receipt)
    print(site,receipt['rna_available'],receipt['files'],sha(target))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analyses',type=Path)
    parser.add_argument('study',type=Path)
    parser.add_argument('site',choices=['Boston','EMBL'])
    issue(**vars(parser.parse_args()))
