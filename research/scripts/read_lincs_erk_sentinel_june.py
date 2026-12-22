"""Consume the shared original June GCT stream for the seven registered LJP006 sentinel measurements."""
import argparse
import gzip
from hashlib import sha256
import sys
from extract_lincs_level3_wells import HEADER,SIZE,HashedInput,select_rows
from extract_signed_lincs_drug_panels import ORIGINAL
from freeze_lincs_erk_sentinels import ROOT,GENES
from review_lincs_level3 import read_archive,observations
from score_lincs_erk_sentinels import direction_summary,NATIVE
from score_lincs_mek_challenge import STANDARD
from score_flat90_transfer import save,RESULTS

JUNE={'PD0325901':'aa545301d734eeba06d4c14bd6455fdd9dc2c8e810daa3065d49f53ccef9e832',
      'selumetinib':'0cc068195e6d2fdd160eea2597beff28b0bead64eafdf7e9ecd49e734cae65d4'}


def score(directory,standard,tight):
    from statistics import mean
    model,_=read_archive(RESULTS/'lincs_mek_kinase_forecast.json.gz',STANDARD)
    std,_=read_archive(RESULTS/'lincs_erk_sentinels.json.gz',standard)
    donor,_=read_archive(RESULTS/'lincs_erk_sentinels_tight.json.gz',tight)
    plan_hash=sha256((ROOT/'docs/LINCS_ERK_SENTINEL_PLAN.md').read_bytes()).hexdigest()
    if std['gene_to_entrez']!=GENES or donor['gene_to_entrez']!=GENES or donor['plan_sha256']!=plan_hash:
        raise ValueError('Different sentinel enrollment')
    known={}
    positions={}
    for drug,digest in JUNE.items():
        known[drug],_=read_archive(directory/f'lincs_{drug.lower()}_level3_wells.json.gz',digest)
        positions.update({w:m['column'] for w,m in known[drug]['sources']['wells'].items()})
    source=HashedInput(sys.stdin.buffer)
    with gzip.GzipFile(fileobj=source) as gct:
        head=[gct.readline() for _ in range(14)]
        if sha256(b''.join(head)).hexdigest()!=HEADER:
            raise ValueError('Different original GCT')
        meta={row[0].strip():row[13:] for row in (line.decode().rstrip('\r\n').split('\t') for line in head[2:])}
        if any(meta['det_plate'][i]+':'+meta['det_well'][i]!=w or not w.startswith('LJP006_') for w,i in positions.items()):
            raise ValueError('Registered sample mismatch')
        signals,probes,landmarks=select_rows(gct,22268,78980,{v:k for k,v in GENES.items()},positions)
    if source.size!=SIZE or source.sha256.hexdigest()!=ORIGINAL or landmarks!=978:
        raise ValueError('June source or landmark cardinality mismatch')
    blocks={}
    for drug,r in known.items():
        wells=r['sources']['wells']
        values={eid:{w:row[w] for w in wells} for eid,row in signals.items()}
        if values['4609']!=r['genes']['4609']:
            raise ValueError('Existing physical MYC wells failed to reproduce')
        curves,coverage=observations(dict(model,plates=model['plates'][drug],gene_to_entrez=GENES),values,set())
        metrics={g:direction_summary(curve,model['doses_uM']) for g,curve in curves.items()}
        errors={}
        for g in NATIVE:
            for h in model['hours']:
                t=donor['minutes'].index(h*60)
                for level,pred in donor['log2_vs_vehicle'].items():
                    errors[f'{g}|{h}|{level}']=mean(abs(curves[g][h,d]-pred[g][t]) for d in model['doses_uM'])
        blocks[drug]=dict(direction=metrics,log2_by_dose={g:{f'{h}:{d}':v for (h,d),v in c.items()} for g,c in curves.items()},
                          native_mae=errors,coverage=coverage,genes=values)
    return dict(primary_forecasts=[standard,tight],previous_well_archives=JUNE,raw_source_sha256=ORIGINAL,source_bytes=source.size,
                gzip_crc_verified=True,rows=probes,drugs=blocks)


if __name__=='__main__':
    from pathlib import Path
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path);cli.add_argument('--standard-sha',required=True);cli.add_argument('--tight-sha',required=True)
    args=cli.parse_args()
    save(RESULTS/'lincs_erk_sentinel_june_sensitivity.json.gz',score(args.directory,args.standard_sha,args.tight_sha))
