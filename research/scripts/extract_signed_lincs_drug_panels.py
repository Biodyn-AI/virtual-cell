"""Recover separately frozen drug panels in one integrity-checked pass through the original June GCT."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

from extract_lincs_level3_wells import HEADER, SIZE, URL, HashedInput, select_rows
from freeze_lincs_mek_inhibitors import DRUGS, registered_wells

ORIGINAL = 'fc7c0eed936dd62d55bd4577b241d27995e833a1371b2a50ab71e64246aaf8ff'


def signature(path, digest):
    body=path.read_bytes()
    if sha256(body).hexdigest()!=digest:
        raise ValueError('Unexpected registered forecast hash: '+str(path))
    return json.loads(gzip.decompress(body))


def recover(stream,mek,mek_digest,ktr_digest,myc_digest,palbo=None,palbo_digest=None):
    names=dict(DRUGS)
    panels=dict(mek['plates'])
    if palbo:
        names['palbociclib']=('palbociclib','BRD-K51313569')
        if palbo['gene_to_entrez']!=mek['gene_to_entrez']:
            raise ValueError('The three compounds have incompatible target rosters')
        panels['palbociclib']=palbo['plates']
    raw=HashedInput(stream)
    with gzip.GzipFile(fileobj=raw) as unpacked:
        header=[unpacked.readline() for _ in range(14)]
        if sha256(b''.join(header)).hexdigest()!=HEADER:
            raise ValueError('Original June GCT header changed')
        annotations={row[0].strip():row[13:] for row in (line.decode().rstrip('\r\n').split('\t') for line in header[2:])}
        source=registered_wells(annotations,panels['selumetinib'],names,mek['doses_uM'])
        for treatment,roster in source.items():
            for plate,ds in roster.items():
                expected=panels[treatment][plate]
                if ds['hours']!=expected['hours'] or ds['drug']!=expected['drug'] or set(ds['DMSO'])!=set(expected['DMSO']):
                    raise ValueError('Archived and signed dose or control list diverge')
        groups={t:{w for x in plates.values() for w in x['DMSO']+list(x['drug'].values())} for t,plates in panels.items()}
        want=set.union(*groups.values())
        cols={p+':'+w:i for i,(p,w) in enumerate(zip(annotations['det_plate'],annotations['det_well'])) if p+':'+w in want}
        if set(cols)!=want or any(len(w)!=189 for w in groups.values()):
            raise ValueError('Unrecognized physical plate/well coverage')
        targets={v:k for k,v in mek['gene_to_entrez'].items()}
        values,records,n_direct=select_rows(unpacked,22268,78980,targets,cols)
    if raw.size!=SIZE or raw.sha256.hexdigest()!=ORIGINAL or n_direct!=978:
        raise ValueError('Archived June full source or physical landmarks changed')
    outputs={}
    for t,keys in groups.items():
        extracted={g:{w:m[w] for w in sorted(keys)} for g,m in values.items()}
        well_meta={w:{'column':cols[w],'source_id':annotations['id'][cols[w]],'compound':annotations['SM_Name'][cols[w]],
                     'dose':annotations['SM_Dose'][cols[w]],'hours':annotations['SM_Time'][cols[w]]} for w in keys}
        primary=palbo_digest if t=='palbociclib' else mek_digest
        outputs[t]=dict(genes=extracted,sources=dict(treatment=t,url=URL,gzip_sha256=ORIGINAL,
                 gzip_sha512=raw.sha512.hexdigest(),gzip_crc_verified=True,gzip_bytes=raw.size,header_sha256=HEADER,
                 forecast_sha256=primary,additional_myc_forecast_sha256=myc_digest if t!='palbociclib' else None,conditional_forecast_sha256=ktr_digest if t=='PD0325901' else None,
                 dimensions=[22268,78980],landmark_rows=n_direct,selected_genes=30,treated_wells=36,dmso_wells=153,
                 wells=well_meta,row_membership=records))
    return outputs


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    cli.add_argument('--mek',type=Path,required=True)
    cli.add_argument('--mek-sha',required=True)
    cli.add_argument('--ktr',type=Path,required=True)
    cli.add_argument('--ktr-sha',required=True)
    cli.add_argument('--myc',type=Path,required=True)
    cli.add_argument('--myc-sha',required=True)
    cli.add_argument('--palbo',type=Path)
    cli.add_argument('--palbo-sha')
    args=cli.parse_args()
    mek=signature(args.mek,args.mek_sha)
    conditional=signature(args.ktr,args.ktr_sha)
    if conditional['simulation']['model_sha256']!=mek['model_sha256']:
        raise ValueError('Different model in the reporter sensitivity')
    if bool(args.palbo)!=bool(args.palbo_sha):
        raise ValueError('The palbociclib panel requires its separate signed forecast')
    signature(args.myc,args.myc_sha)
    palbo=signature(args.palbo,args.palbo_sha) if args.palbo else None
    for treatment,output in recover(sys.stdin.buffer,mek,args.mek_sha,args.ktr_sha,args.myc_sha,palbo,args.palbo_sha).items():
        body=gzip.compress(json.dumps(output,allow_nan=False,sort_keys=True,separators=(',',':')).encode(),mtime=0)
        target=args.output/f'lincs_{treatment.lower()}_level3_wells.json.gz'
        if target.exists() and target.read_bytes()!=body:
            raise ValueError('Different earlier readback '+str(target))
        target.write_bytes(body)
        print(treatment,sha256(body).hexdigest(),flush=True)
