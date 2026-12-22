"""Recover the registered June 2015 LINCS directly measured genes and plate wells."""
import argparse
import gzip
from hashlib import sha256,sha512
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
NAME='GSE70138_Broad_LINCS_Level3_INF_mlr12k_n78980x22268_2015-06-30.gct.gz'
URL='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/'+NAME
SIZE=4605575220
FREEZE='4361a40815ba86bba1e6cc740c8ffa794ef6f8c072e5c89361363ef31391d747'
HEADER='baec056e3fdbb3d69a42d881b4d7b919773065e81b26c5b38dd5b6200fe126a2'
FIELDS=['id','pr_analyte_id','pr_analyte_num','pr_bset_id','pr_lua_id','pr_pool_id','pr_gene_id','pr_gene_symbol',
        'pr_gene_title','pr_is_bing','pr_is_inf','pr_is_lmark','pr_model_id']


class HashedInput:
    """Hash the entire compressed byte stream as gzip reads and validates its footer."""
    def __init__(self,stream):
        self.stream=stream
        self.size=0
        self.sha256=sha256()
        self.sha512=sha512()

    def read(self,size=-1):
        chunk=self.stream.read(size)
        self.size+=len(chunk)
        self.sha256.update(chunk)
        self.sha512.update(chunk)
        return chunk


def select_rows(stream,nrows,ncols,targets,well_columns):
    values,records={}, {g:{'direct':None,'alternatives':[]} for g in targets}
    landmark_rows=0
    for _ in range(nrows):
        line=stream.readline()
        if not line.endswith(b'\n') or line.count(b'\t')!=len(FIELDS)-1+ncols:
            raise ValueError('Truncated or misaligned expression row')
        fields=line.split(b'\t',len(FIELDS))
        gene=fields[6].decode()
        is_landmark=fields[11]==b'Y'
        landmark_rows+=is_landmark
        if gene not in targets:
            continue
        record={k:v.decode() for k,v in zip(FIELDS,fields[:-1])}
        if not is_landmark:
            records[gene]['alternatives'].append(record)
            continue
        if (gene in values or record['pr_gene_symbol']!=targets[gene] or record['pr_model_id']!='-666' or
                not record['pr_analyte_id'].startswith('Analyte ') or not record['pr_lua_id'].startswith('LUA-')):
            raise ValueError('Ambiguous measured landmark row for '+gene+': '+str(record))
        measured=fields[-1].rstrip(b'\r\n').split(b'\t')
        selected={well:float(measured[col]) for well,col in well_columns.items()}
        if any(not math.isfinite(v) or v==-666 for v in selected.values()):
            raise ValueError('Missing registered landmark intensity for '+gene)
        records[gene]['direct']=record
        values[gene]=selected
    if stream.read(1) or set(values)!=set(targets):
        raise ValueError('Trailing source rows or missing measured genes: '+str(sorted(set(targets)-set(values))))
    return values,records,landmark_rows


def match_measurement_probes(level3,level2):
    keys=['id','pr_analyte_id','pr_analyte_num','pr_bset_id','pr_lua_id','pr_pool_id','pr_gene_id','pr_gene_symbol']
    if level3.keys()!=level2.keys():
        raise ValueError('Different landmark roster in the two releases')
    for gene,meta in level3.items():
        lm,raw=meta['direct'],level2[gene]
        if lm['pr_is_lmark']!='Y' or raw['pr_is_lmark']!='1' or any(raw[k]!=lm[k] for k in keys):
            raise ValueError('Physical probe identity differs for '+gene)
    return sorted(level3)


def level2_identity(level2,level3):
    # Read row annotations only. Level 2 uses a numeric landmark flag and
    # omits the Level 3 model-id column for its 978 physically measured probes.
    packed=level3.read_bytes()
    direct=json.loads(gzip.decompress(packed))['sources']['row_membership']
    names=FIELDS[:-1]
    records={}
    with gzip.open(level2,'rb') as text:
        if text.readline()!=b'#1.3\n' or text.readline()!=b'978\t78980\t11\t11\n':
            raise ValueError('Expected contemporaneous June Level 2 text GCT')
        if text.readline().decode().split('\t')[:12]!=names:
            raise ValueError('Unexpected Level 2 row descriptors')
        for _ in range(11):
            text.readline()
        for row in text:
            if row.count(b'\t')!=78991:
                raise ValueError('Malformed Level 2 readback row')
            fields=row.split(b'\t',12)
            gene=fields[6].decode()
            if gene in direct:
                if gene in records:
                    raise ValueError('Duplicate current Level 2 landmark '+gene)
                records[gene]={k:v.decode() for k,v in zip(names,fields[:-1])}
    return dict(level3_subset_sha256=sha256(packed).hexdigest(),level2_sha256=sha256(level2.read_bytes()).hexdigest(),
                matched_landmarks=match_measurement_probes(direct,records),physical_source_rows=records)


def extract(stream,registry_path):
    freeze_path=ROOT/'results/lincs_gefitinib_dose_forecast.json.gz'
    frozen=freeze_path.read_bytes()
    if sha256(frozen).hexdigest()!=FREEZE:
        raise ValueError('Different drug and well preregistration')
    design=json.loads(gzip.decompress(frozen))
    registry=json.loads(registry_path.read_bytes())
    expected=registry['historical'][NAME+'.metadata.gz']['col_indices']
    wells={}
    for plate,p in design['plates'].items():
        hours=24 if '_24H_' in plate else 3
        wells.update({w:('gefitinib',float(dose),hours) for dose,w in p['drug'].items()})
        wells.update({w:('DMSO',-666.,hours) for w in p['DMSO']})
    if set(wells)!=set(expected) or len(wells)!=189 or sum(n=='gefitinib' for n,d,h in wells.values())!=36:
        raise ValueError('Mismatch in registered drug and control wells')
    targets={str(entrez):symbol for symbol,entrez in design['gene_to_entrez'].items()}
    if len(targets)!=30:
        raise ValueError('Expected 30 unique registered gene identifiers')
    raw=HashedInput(stream)
    with gzip.GzipFile(fileobj=raw) as text:
        header=[text.readline() for _ in range(14)]
        if sha256(b''.join(header)).hexdigest()!=HEADER or header[:2]!=[b'#1.3\n',b'22268\t78980\t12\t11\n']:
            raise ValueError('Original GCT sample header differs')
        if header[2].decode().split('\t')[:13]!=FIELDS:
            raise ValueError('Incorrect row annotations')
        annotations={}
        for line in header[2:]:
            row=line.rstrip(b'\r\n').split(b'\t')
            if len(row)!=13+78980:
                raise ValueError('Malformed well annotation')
            annotations[row[0].decode().strip()]={w:row[13+exp['column']].decode() for w,exp in expected.items()}
        columns={}
        for well,(drug,dose,hours) in wells.items():
            a={n:row[well] for n,row in annotations.items()}
            if (well!=a['det_plate']+':'+a['det_well'] or a['id']!=expected[well]['source_id'] or
                a['CL_Name']!='MCF10A' or a['SM_Name']!=drug or float(a['SM_Dose'])!=dose or
                float(a['SM_Time'])!=hours or a['SM_Time_Unit']!='h' or
                (drug=='gefitinib' and (a['SM_Dose_Unit']!='um' or a['SM_LINCS_ID']!='BRD-K64052750'))):
                raise ValueError('Mismatched source condition or sample: '+well)
            columns[well]=expected[well]['column']
        values,metadata,landmarks=select_rows(text,22268,78980,targets,columns)
    if raw.size!=SIZE:
        raise ValueError('Compressed matrix is incomplete')
    return dict(genes=values,sources=dict(release='GSE70138 June 2015 Level 3',url=URL,gzip_bytes=raw.size,
                gzip_sha256=raw.sha256.hexdigest(),gzip_sha512=raw.sha512.hexdigest(),gzip_crc_verified=True,
                header_sha256=HEADER,forecast_sha256=FREEZE,registry_sha256=sha256(registry_path.read_bytes()).hexdigest(),
                dimensions=[22268,78980],landmark_rows=landmarks,selected_genes=len(values),treated_wells=36,
                dmso_wells=len(wells)-36,wells=expected,row_membership=metadata))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('registry',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--gct',type=Path,help='Read a local original instead of a compressed stream on stdin')
    cli.add_argument('--level2-probe-check',type=Path,help='Check June Level 2 physical probes against the saved subset')
    args=cli.parse_args()
    if args.level2_probe_check:
        proof=level2_identity(args.level2_probe_check,args.output)
        target=args.output.with_name('lincs_level3_probe_identity.json')
        payload=json.dumps(proof,indent=2,sort_keys=True)+'\n'
        if target.exists() and target.read_text()!=payload:
            raise ValueError('Different physical-probe comparison already saved')
        target.write_text(payload)
        print(len(proof['matched_landmarks']),'physical probes reconciled')
        sys.exit(0)
    if args.gct:
        with args.gct.open('rb') as source:
            report=extract(source,args.registry)
    else:
        report=extract(sys.stdin.buffer,args.registry)
    body=gzip.compress(json.dumps(report,sort_keys=True,allow_nan=False,separators=(',',':')).encode(),mtime=0)
    if args.output.exists() and args.output.read_bytes()!=body:
        raise ValueError('Different expression readback already saved')
    args.output.write_bytes(body)
    print(report['sources']['landmark_rows'],'measured landmark rows',len(report['genes']),'selected; compressed SHA256',
          report['sources']['gzip_sha256'],flush=True)
