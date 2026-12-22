"""Recover signed direct landmarks and physical controls from the distinct LJP005 plate batch."""
import argparse
import gzip
from hashlib import sha256
from math import isfinite,log2
from pathlib import Path
import sys

from extract_lincs_level3_wells import HEADER,SIZE,HashedInput,select_rows,FIELDS
from extract_signed_lincs_drug_panels import ORIGINAL
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_lincs_dose_transfer import LEVEL2_SHA

SEAL=RESULTS/'myc_adaptive_ljp005_seal.json.gz'


def columns_for(meta,plates,compounds):
    wanted={}
    for drug,studies in plates.items():
        for p in studies.values():
            for dose,w in p['drug'].items():
                require(w not in wanted,'Duplicate treatment well')
                wanted[w]=(drug,p['hours'],float(dose))
            for w in p['DMSO']:
                require(w not in wanted or wanted[w]==('DMSO',p['hours'],None),'Inconsistent shared vehicle')
                wanted[w]=('DMSO',p['hours'],None)
    indices={}
    for i,(plate,well) in enumerate(zip(meta['det_plate'],meta['det_well'],strict=True)):
        key=plate+':'+well
        if key not in wanted:
            continue
        drug,h,d=wanted[key]
        require(key not in indices and meta['SM_Name'][i]==drug and meta['CL_Name'][i]=='MCF10A'
                and float(meta['SM_Time'][i])==h and meta['SM_Time_Unit'][i]=='h','Well identity does not agree with registration')
        if d is not None:
            require(float(meta['SM_Dose'][i])==d and meta['SM_Dose_Unit'][i]=='um' and meta['SM_LINCS_ID'][i]==compounds[drug],'Drug concentration or identifier changed')
        indices[key]=i
    require(indices.keys()==wanted.keys(),'Missing registered physical well')
    return indices


def extract(level,origin,seal_sha):
    require(sha(SEAL)==seal_sha,'Wrong adaptive forecast seal')
    seal=read_json(SEAL)
    design_path=RESULTS/'myc_adaptive_ljp005_tight.json.gz'
    require(sha(design_path)==seal['tight_sha256'],'Adaptive model grid changed')
    design=read_json(design_path)
    targets={v:k for k,v in design['gene_to_entrez'].items()}
    if level=='june3':
        compressed=HashedInput(sys.stdin.buffer)
        with gzip.GzipFile(fileobj=compressed) as stream:
            header=[stream.readline() for _ in range(14)]
            require(sha256(b''.join(header)).hexdigest()==HEADER,'Original GCT header changed')
            meta={x[0].strip():x[13:] for x in (r.decode().rstrip('\r\n').split('\t') for r in header[2:])}
            columns=columns_for(meta,design['plates'],design['brd_ids'])
            genes,probes,n=select_rows(stream,22268,78980,targets,columns)
        require(n==978 and compressed.sha256.hexdigest()==ORIGINAL and compressed.size==SIZE,'Wrong full June release')
        source=ORIGINAL
    else:
        require(origin and sha(origin)==LEVEL2_SHA,'Wrong raw landmark release')
        genes={};probes={}
        with gzip.open(origin,'rt') as stream:
            require(stream.readline().strip()=='#1.3' and stream.readline().split()==['978','78980','11','11'],'Different raw GCT dimensions')
            head=[stream.readline().rstrip('\r\n').split('\t') for _ in range(12)]
            require(head[0][:12]==FIELDS[:-1],'Raw measurements changed format')
            meta={a[0].strip():a[12:] for a in head};columns=columns_for(meta,design['plates'],design['brd_ids'])
            n=0
            for line in stream:
                r=line.rstrip('\r\n').split('\t',12);n+=1
                if r[6] not in targets:
                    continue
                require(r[6] not in genes and r[7]==targets[r[6]] and r[11]=='1','Unexpected or inferred landmark')
                v=r[-1].split('\t');require(len(v)==78980,'Raw measurement columns changed')
                values={w:float(v[i]) for w,i in columns.items()};require(all(isfinite(x) and x>0 for x in values.values()),'Missing raw target')
                genes[r[6]]={w:log2(x) for w,x in values.items()};probes[r[6]]=dict(zip(FIELDS[:-1],r[:12]))
            require(n==978 and genes.keys()==targets.keys(),'Incomplete physical landmarks')
        source=LEVEL2_SHA
    return dict(level=level,source_sha256=source,forecast_seal_sha256=seal_sha,columns=columns,genes=genes,probe_records=probes,
                extractor_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('level',choices=['june3','raw2']);cli.add_argument('seal_sha')
    cli.add_argument('--source',type=Path);cli.add_argument('--output',required=True,type=Path)
    args=cli.parse_args();save(args.output,extract(args.level,args.source,args.seal_sha))
