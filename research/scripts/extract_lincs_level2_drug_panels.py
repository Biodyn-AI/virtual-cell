"""Extract the registered drug wells in the 978-probe June Level 2 matrix."""
import argparse
import gzip
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path
from statistics import median

from extract_signed_lincs_drug_panels import signature
from freeze_lincs_mek_inhibitors import DRUGS,registered_wells
from extract_lincs_level3_wells import FIELDS

SOURCE_SHA='b574ea1e0147e72515b229017da3928f42ef2cbfcbef94b0e6bd8aef6e681868'


def scan(path, panels, targets, doses):
    if sha256(path.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('Wrong June physical landmark source')
    compounds=dict(DRUGS,palbociclib=('palbociclib','BRD-K51313569'))
    wanted={w for group in panels.values() for p in group.values() for w in p['DMSO']+list(p['drug'].values())}
    lookup={}
    probes={}
    missing={}
    signals={}
    with gzip.open(path,'rt') as stream:
        if stream.readline()!='#1.3\n' or stream.readline().split()!=['978','78980','11','11']:
            raise ValueError('Unexpected Level 2 dimensions')
        head=[stream.readline().rstrip('\r\n').split('\t') for _ in range(12)]
        if head[0][:12]!=FIELDS[:-1] or any(len(row)!=78992 for row in head):
            raise ValueError('Unexpected Level 2 sample header')
        meta={a[0].strip():a[12:] for a in head}
        observed=registered_wells(meta,panels['selumetinib'],compounds,doses)
        for drug,plates in observed.items():
            for p,configuration in plates.items():
                committed=panels[drug][p]
                if (configuration['hours']!=committed['hours'] or set(configuration['DMSO'])!=set(committed['DMSO'])
                    or configuration['drug']!=committed['drug']):
                    raise ValueError('Different registered Level 2 plate')
        for i,(p,well) in enumerate(zip(meta['det_plate'],meta['det_well'])):
            key=p+':'+well
            if key in wanted:
                if key in lookup:
                    raise ValueError('Duplicate source well')
                lookup[key]=i
        if set(lookup)!=wanted:
            raise ValueError('Missing source wells')
        for line in stream:
            row=line.rstrip('\r\n').split('\t',12)
            gene=row[6]
            if gene in signals or row[11]!='1':
                raise ValueError('Ambiguous non-landmark row')
            readings=row[-1].split('\t')
            if len(readings)!=78980:
                raise ValueError('Malformed measurement row')
            probes[gene]=dict(zip(FIELDS[:-1],row[:-1]))
            signal={}
            for well,i in lookup.items():
                v=float(readings[i])
                if isfinite(v) and v>0:
                    signal[well]=log2(v)
                else:
                    missing.setdefault(well,[]).append(gene)
            signals[gene]=signal
    if len(signals)!=978 or any(probes[g]['pr_gene_symbol']!=symbol for symbol,g in targets.items()):
        raise ValueError('Mismatch in measured probes or target symbols')
    return signals,probes,missing,lookup


def plate_centers(signals, plates, targets):
    reports={}
    for plate,spec in plates.items():
        reports[plate]={}
        for dose,well in spec['drug'].items():
            delta={g:v[well]-median(v[w] for w in spec['DMSO']) for g,v in signals.items()
                   if well in v and all(w in v for w in spec['DMSO'])}
            center=median(delta.values())
            reports[plate][dose]=dict(treated_well=well,n_landmarks=len(delta),landmark_median_contrast=center,
                  centered_log2_vs_vehicle={g:delta[g]-center for g in targets.values() if g in delta},
                  raw_log2_vs_vehicle={g:delta[g] for g in targets.values() if g in delta})
    return reports


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path',type=Path)
    cli.add_argument('output',type=Path)
    for label in ('mek','ktr','myc','palbo'):
        cli.add_argument('--'+label,type=Path,required=True)
        cli.add_argument('--'+label+'-sha',required=True)
    args=cli.parse_args()
    refs={label:signature(getattr(args,label),getattr(args,label+'_sha')) for label in ('mek','ktr','myc','palbo')}
    panels=dict(refs['mek']['plates'],palbociclib=refs['palbo']['plates'])
    targets=refs['mek']['gene_to_entrez']
    if refs['palbo']['gene_to_entrez']!=targets:
        raise ValueError('Unmatched target registration')
    signals,probes,missing,lookup=scan(args.path,panels,targets,refs['mek']['doses_uM'])
    for drug,plates in panels.items():
        wells={w for p in plates.values() for w in p['DMSO']+list(p['drug'].values())}
        measured={g:{w:signals[g][w] for w in wells if w in signals[g]} for g in targets.values()}
        metadata=dict(release='GSE70138 June 2015 Level 2',treatment=drug,gzip_sha256=SOURCE_SHA,landmark_rows=978,
                      treated_wells=36,dmso_wells=153,column_positions={w:lookup[w] for w in wells},
                      selected_physical_probes={g:probes[g] for g in targets.values()},
                      nonpositive_or_missing_by_well={w:missing[w] for w in wells if w in missing},
                      forecast_sha256=args.palbo_sha if drug=='palbociclib' else args.mek_sha,
                      additional_myc_forecast_sha256=args.myc_sha if drug!='palbociclib' else None,
                      conditional_forecast_sha256=args.ktr_sha if drug=='PD0325901' else None)
        output=dict(genes=measured,centered_plate_contrasts=plate_centers(signals,plates,targets),sources=metadata)
        body=gzip.compress(json.dumps(output,allow_nan=False,sort_keys=True,separators=(',',':')).encode(),mtime=0)
        dest=args.output/f'lincs_{drug.lower()}_level2_wells.json.gz'
        if dest.exists() and dest.read_bytes()!=body:
            raise ValueError('Different Level 2 drug readback already saved')
        dest.write_bytes(body)
        print(drug,sha256(body).hexdigest())
