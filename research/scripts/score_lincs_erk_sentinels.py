"""Read only the registered LJP006 MEK sentinel genes, then test coordinated RNA recovery."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from math import isfinite,log2
from pathlib import Path
from statistics import mean,median
import urllib.request
from extract_lincs_level3_wells import FIELDS
from extract_lincs_level2_drug_panels import SOURCE_SHA
from extract_lincs_release_wells import MATRIX_URL,MATRIX_BYTES,MATRIX_ETAG,registered_positions,chunk_values
from freeze_lincs_erk_sentinels import GENES,NATIVE,PLAN,ROOT
from review_lincs_level3 import read_archive,observations
from score_lincs_mek_challenge import STANDARD

RAW={'PD0325901':'debf924ee1dea0f0ce2602de02bee6dc2445261ef9e1247a0b4f754ad02bf16c',
     'selumetinib':'c5a435bb4dc3ab30f627721f86482ce1051a228ab6797ccd4a6d6fd391973a98'}
LATER={'PD0325901':'8950b626cf681157f41b1551dc9cf0f9cd0d46c2fbc5120737bfc095d127f612',
       'selumetinib':'7bbf396ab755c3f8399734f7ec634f451f403978659bf4770d70d5de29888e2a'}
GENEINFO='e739d06bad42ff9285c00b778e65d8999425062a3375cc7e7cdab0e7154490b5'


def direction_summary(folds,doses):
    early=[folds[3,d] for d in doses]
    late=[folds[24,d] for d in doses]
    changes=[b-a for a,b in zip(early,late)]
    return dict(early_suppressed=sum(a<0 for a in early),positive_late_minus_early=sum(d>0 for d in changes),
                suppressed_then_recover=sum(a<0 and b>a for a,b in zip(early,late)),
                crosses_vehicle=sum(a<0<=b for a,b in zip(early,late)),median_late_minus_early=median(changes),
                median_3h=median(early),median_24h=median(late),paired_doses=len(doses))


def raw_readings(path,positions):
    from score_flat90_transfer import sha
    if sha(path)!=SOURCE_SHA:
        raise ValueError('Original Level 2 physical matrix differs')
    row_records={}
    signals={}
    with gzip.open(path,'rt') as stream:
        if stream.readline()!='#1.3\n' or stream.readline().split()!=['978','78980','11','11']:
            raise ValueError('Wrong raw matrix dimensions')
        header=[stream.readline().rstrip('\r\n').split('\t') for _ in range(12)]
        if header[0][:12]!=FIELDS[:-1]:
            raise ValueError('Wrong raw matrix labels')
        meta={row[0].strip():row[12:] for row in header}
        for well,pos in positions.items():
            if meta['det_plate'][pos]+':'+meta['det_well'][pos]!=well or not well.startswith('LJP006_'):
                raise ValueError('Physical sample coordinate mismatch')
        for line in stream:
            row=line.rstrip('\r\n').split('\t',12)
            gene=row[7]
            if gene not in GENES:
                continue
            if row[6]!=GENES[gene] or row[11]!='1' or gene in row_records:
                raise ValueError('Ambiguous physical sentinel '+gene)
            values=row[-1].split('\t')
            if len(values)!=78980:
                raise ValueError('Raw row cardinality changed')
            readings={well:float(values[pos]) for well,pos in positions.items()}
            signals[GENES[gene]]={w:log2(v) for w,v in readings.items() if v>0 and isfinite(v)}
            row_records[gene]=dict(zip(FIELDS[:-1],row[:-1]))
    if set(row_records)!=set(GENES):
        raise ValueError('Not all sentinels physically measured')
    return signals,row_records


def later_readings(positions):
    import fsspec
    import h5py
    url='https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/geneinfo_beta.txt'
    with urllib.request.urlopen(url,timeout=30) as stream:
        source=stream.read()
    if sha256(source).hexdigest()!=GENEINFO:
        raise ValueError('Different Broad gene identity source')
    rows={r['gene_symbol']:r for r in csv.DictReader(io.StringIO(source.decode()),delimiter='\t') if r['gene_symbol'] in GENES}
    if any(rows[g]['feature_space']!='landmark' or rows[g]['gene_id']!=eid for g,eid in GENES.items()):
        raise ValueError('Incorrect reprocessed sentinel identity')
    with fsspec.open(MATRIX_URL,'rb',block_size=262144) as remote,h5py.File(remote,'r') as hdf:
        matrix=hdf['/0/DATA/0/matrix']
        if remote.size!=MATRIX_BYTES or matrix.shape!=(3026460,12328) or matrix.chunks!=(262,1000):
            raise ValueError('Different 2020 matrix')
        ids=hdf['/0/META/COL/id']
        for well,pos in positions.items():
            if not well.startswith('LJP006_') or ids[pos].decode()!=well:
                raise ValueError('Reprocessed physical coordinate mismatch')
        genes=registered_positions(hdf['/0/META/ROW/id'],set(GENES.values()))
        if set(genes)!=set(GENES.values()):
            raise ValueError('Missing reprocessed gene')
        return chunk_values(matrix,positions,genes,matrix.chunks),dict(rows=rows,positions=genes,matrix_etag=MATRIX_ETAG)


def score(work,raw_path,std_hash,tight_hash):
    out=ROOT/'results'
    model,model_sha=read_archive(out/'lincs_mek_kinase_forecast.json.gz',STANDARD)
    std,_=read_archive(out/'lincs_erk_sentinels.json.gz',std_hash)
    tight,_=read_archive(out/'lincs_erk_sentinels_tight.json.gz',tight_hash)
    if (tight['gene_to_entrez']!=GENES or std['gene_to_entrez']!=GENES or std['registration_sha256']!=model_sha
        or tight['plan_sha256']!=sha256(PLAN.read_bytes()).hexdigest()):
        raise ValueError('Different module or sentinel forecast')
    discrepancy=max(abs(a-b) for arm,curves in std['log2_vs_vehicle'].items() for g,values in curves.items()
                    for a,b in zip(values,tight['log2_vs_vehicle'][arm][g]))
    if discrepancy>=1e-5:
        raise ValueError('Numerically inconsistent native forecasts')
    raw_ref,later_ref={},{}
    raw_pos,later_pos={},{}
    for drug in RAW:
        raw_ref[drug],_=read_archive(work/f'lincs_{drug.lower()}_level2_wells.json.gz',RAW[drug])
        later_ref[drug],_=read_archive(work/f'lincs_{drug.lower()}_level3_2020_wells.json.gz',LATER[drug])
        raw_pos.update(raw_ref[drug]['sources']['column_positions'])
        later_pos.update(later_ref[drug]['sources']['column_positions'])
    raw,raw_meta=raw_readings(raw_path,raw_pos)
    later,later_meta=later_readings(later_pos)
    scored={}
    for drug,controls in model['plates'].items():
        design=dict(model,gene_to_entrez=GENES,plates=controls)
        raw_allowed=set(raw_ref[drug]['sources']['column_positions'])
        later_allowed=set(later_ref[drug]['sources']['column_positions'])
        missed={g:sorted(raw_allowed-raw[entrez].keys()) for g,entrez in GENES.items()}
        complete=raw_allowed-set.union(*(set(w) for w in missed.values()))
        raw_sub={eid:{w:v[w] for w in complete} for eid,v in raw.items()}
        later_sub={eid:{w:v[w] for w in later_allowed} for eid,v in later.items()}
        for measured,reference in [(raw_sub,raw_ref[drug]),(later_sub,later_ref[drug])]:
            if any(v!=reference['genes']['4609'][w] for w,v in measured['4609'].items()):
                raise ValueError('Known MYC per-well response failed to reproduce')
        centered={g:v.copy() for g,v in raw_sub.items()}
        for plate,config in controls.items():
            for dose,well in config['drug'].items():
                delta=raw_ref[drug]['centered_plate_contrasts'][plate][dose]['landmark_median_contrast']
                for values in centered.values():
                    if well in values:
                        values[well]-=delta
        analyses={}
        for label,signals,excluded in [('raw2',raw_sub,set()),('centered_raw2',centered,set()),
                                       ('matched_raw2',raw_sub,complete-later_allowed),('broad2020',later_sub,set())]:
            curves,coverage=observations(design,signals,excluded)
            dose=model['doses_uM']
            metrics={g:direction_summary(values,dose) for g,values in curves.items()}
            errors={}
            for g in NATIVE:
                for hour in model['hours']:
                    t=model['minutes'].index(60*hour)
                    for arm in model['residuals']:
                        predicted=tight['log2_vs_vehicle'][str(arm)][g][t]
                        errors[f'{g}|{hour}|{arm}']=mean(abs(curves[g][hour,d]-predicted) for d in dose)
            exact={g:{f'{h}:{d}':v for (h,d),v in c.items()} for g,c in curves.items()}
            analyses[label]=dict(direction=metrics,coverage=coverage,log2_by_dose=exact,native_mae=errors)
        scored[drug]=dict(analyses=analyses,raw_missing_wells=missed,raw_wells=raw_sub,reprocessed_wells=later_sub)
    return dict(scored=scored,forecast_sha256=[std_hash,tight_hash],standard_tight_maximum=discrepancy,
                raw_probe_meta=raw_meta,reprocessed_probe_meta=later_meta,raw_source_sha256=SOURCE_SHA,
                original_raw_well_sources=RAW,later_well_sources=LATER)


if __name__=='__main__':
    from score_flat90_transfer import save
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path);cli.add_argument('raw_path',type=Path)
    cli.add_argument('--standard-sha',required=True);cli.add_argument('--tight-sha',required=True)
    args=cli.parse_args()
    save(ROOT/'results/lincs_erk_sentinel_transfer.json.gz',score(args.work,args.raw_path,args.standard_sha,args.tight_sha))
