"""Score the frozen HGF cross-ligand forecast against two Gross MCF10A assays in RAM."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import runpy
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
RNA='scripts/score_dusp6_gse152409.py'
RPPA='scripts/score_gross_rppa_erk.py'
PBS='results/gse152409_dusp6_score.json'
FORECAST='results/dusp6_hgf_forecast.json'
OUT='results/dusp6_hgf_observation.json'
PINS={RNA:'89b924823997084393838e4f7d7fe307beeedb934d18d073987fa0ae22402378',
      RPPA:'52b4e5fa7135f2df5699fe483ef1b6535ac8a233a9c8aa307926f42220a94780',
      PBS:'32072417842afd8d2b10dcb81921b8c5102fddd843abed1a14da648d89e5060d'}
HOURS=(1,4,8,24,48)
TARGET='MAPK_pT202_Y204'
# Head-verified byte counts and independent biological specimen metadata fingerprints.
SAMPLES={
4614844:('02_RNA_PBS_24_S14_L007',6386660,'bc17403447f65c10524ee53fbadf503572aaabc2fa70b3249b0013a4023cc8d3'),
4614845:('03_RNA_PBS_24_S9_L006',6401510,'ead52283549d074b73119f0795cd4038a5da153fd939a04a316527b07d5d9ba3'),
4614846:('04_RNA_PBS_24_5nM_S25_L007',6371197,'a99ace178241fe56f21c9a88603bd6637325f78d0812334180829ce93d4ec226'),
4614847:('02_RNA_PBS_48_5nM_S28_L007',6370669,'46f8d5068a15253cc07794c0c9c2adaa1769ac83beef96686fbd8d7f90d6eab3'),
4614848:('03_RNA_PBS_48_S5_L005',6380549,'f0831893f79e2a09c82043d73de872504dcb72f7b54fe1d556314c4caade51a5'),
4614849:('04_RNA_PBS_48_5nM_S13_L004',6365881,'e9ce9bd27a585fa7a1de33a4985ddf4c8d31316d76fce2694c751019c88aa219'),
4614868:('02_RNA_HGF_24_S4_L004',6398276,'4955ccd531591a3a8ab971671b42fab35c0ff4d11c8cff50522fcd4008e99271'),
4614869:('03_RNA_HGF_24_S19_L008',6399622,'37ed585de3d8f52cc9c5db6075db510c77cf06b0c90c50619b5d9d6d252e5dcd'),
4614870:('04_RNA_HGF_24_5nM_S22_L006',6374981,'0bab536ba67f64b9632e381bd0627ea37be16ba0ab2411990647aa6765b400e1'),
4614871:('02_RNA_HGF_48_S4_L001',6375646,'ab899d7b909820bf2e29c1ef2402757b884912532e2b2c9d51f4b29c2010d138'),
4614872:('03_RNA_HGF_48_S10_L006',6377794,'1adc5eab0c990ac27152edfdc6c3766e6397d5605cf1b026cc002a715e4f0ae2'),
4614873:('04_RNA_HGF_48_5nM_S16_L004',6379316,'1822d24342a2aface5fc61230742311901eff576f10b6f454a67d8075eda12f4')}


def need(ok,msg):
    if not ok: raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def groups(hour,nominal):
    return tuple([n for n,(suffix,_,_) in SAMPLES.items() if f'_RNA_{label}_{hour}_' in suffix
                  and (nominal or '5nM' not in suffix)] for label in ('PBS','HGF'))


def rppa_contrasts(stream):
    read=csv.reader(stream,strict=True)
    header=next(read)
    need(header[0]=='antibody' and len(set(header))==len(header),'RPPA header')
    picked=None
    for row in read:
        need(len(row)==len(header),'RPPA width')
        if row[0]==TARGET:
            need(picked is None,'Duplicate HGF pERK target')
            picked=[float(row[header.index('HGF_'+str(h))])-float(row[header.index('PBS_'+str(h))]) for h in HOURS]
    need(picked is not None and all(map(math.isfinite,picked)),'Missing/nonfinite pERK')
    return picked


def compare(measured,predicted):
    need(len(measured)==len(predicted)>0 and all(math.isfinite(x) and x>0 for x in [*measured,*predicted]),'Positive folds')
    observed=list(map(math.log2,measured))
    errors=[math.log2(p)-o for p,o in zip(predicted,observed)]
    mae=statistics.fmean(map(abs,errors));null=statistics.fmean(map(abs,observed))
    return dict(predicted_fold=predicted,observed_log2=observed,error_log2=errors,mae_log2=mae,
                null_mae_log2=null,mae_gain_log2=null-mae)


def score(sha):
    need(not (ROOT/OUT).exists(),'Fresh score required')
    b=(ROOT/FORECAST).read_bytes()
    need(digest(b)==sha,'Forecast checksum')
    pred=json.loads(b)
    need(pred['hours']==list(HOURS) and len(pred['forecasts'])==4,'Forecast grid')
    expected={(model,mass) for model in ('native','feedback') for mass in (79.7,90.)}
    seen=set()
    for c in pred['forecasts']:
        match=[(m,mw) for m,mw in expected if m==c['model'] and math.isclose(c['HGF_nM'],40/mw,rel_tol=1e-12)]
        need(len(match)==1 and match[0] not in seen,'Unique dose/variant')
        seen.add(match[0])
        for key in ('DUSP6_fold','pERK_fold'):
            need(len(c[key])==5 and all(math.isfinite(v) and v>0 for v in c[key]),'Finite positive forecast')
    for path,identity in PINS.items():need(digest((ROOT/path).read_bytes())==identity,'Helper/parent pin')
    rna,rppa=(runpy.run_path(str(ROOT/p)) for p in (RNA,RPPA))
    old=json.loads((ROOT/PBS).read_bytes())
    need(old['scored'] and old['annotation_sha256']==rna['GENES_SHA'],'Previously authenticated GENCODE v24')
    records={}
    for gsm,(suffix,size,mdsha) in SAMPLES.items():
        _,_,group,hour,*_=suffix.split('_')
        base=f'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4614nnn/GSM{gsm}/suppl/'
        url=base+f'GSM{gsm}_RNA171220LH_{suffix}_abundance.tsv.gz'
        m=rna['get'](f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM{gsm}&targ=self&form=text&view=brief',16384)
        required=['!Sample_series_id = GSE152409','!Sample_platform_id = GPL16791','GENCODE V24 (GRCh38.p5)',
                  'Kallisto (v. 0.43.0)','transcripts-per-million','treatment: '+group,'timepoint: '+hour+' h',
                  'treatment concentration: '+('40' if group=='HGF' else '0')+' ng/ml',url.replace('https://','ftp://')]
        need(digest(m)==mdsha and all(s in m.decode() for s in required),'GEO metadata '+str(gsm))
        records[gsm]=dict(url=url,gzip_bytes=size,GEO_SOFT_sha256=mdsha,ambiguous_5nM_filename='5nM' in suffix)
    for gsm,row in records.items():
        if str(gsm) in old['libraries']:
            previous=old['libraries'][str(gsm)]
            need(all(row[k]==previous[k] for k in row),'Previous PBS metadata')
            row.update(previous)
        else:
            body=rna['get'](row['url'],row['gzip_bytes'])
            need(len(body)==row['gzip_bytes'],'RNA length')
            row.update(rna['sum_target'](body),gzip_sha256=digest(body))
            del body
    panels={}
    for nominal,label in ((False,'primary'),(True,'all_nominal')):
        panels[label]=[]
        for hour in HOURS[-2:]:
            p,h=groups(hour,nominal)
            pm,hm=(statistics.fmean(records[x]['DUSP6_sum_TPM'] for x in group) for group in (p,h))
            need(min(pm,hm)>0,'RNA group means')
            panels[label].append(dict(hour=hour,PBS=p,HGF=h,PBS_mean_TPM=pm,HGF_mean_TPM=hm,fold=hm/pm))
    body=rna['get'](rppa['MATRIX_URL'],rppa['MATRIX_SIZE'])
    need(len(body)==rppa['MATRIX_SIZE'] and digest(body)==rppa['MATRIX_SHA256'],'Author RPPA checksum')
    observed=rppa_contrasts(io.StringIO(body.decode(),newline=''))
    assays=[]
    for f in pred['forecasts']:
        assessed={name:compare([r['fold'] for r in rows],f['DUSP6_fold'][-2:]) for name,rows in panels.items()}
        assays.append(dict(model=f['model'],HGF_nM=f['HGF_nM'],RNA=assessed,pERK=compare([2**x for x in observed],f['pERK_fold'])))
    return dict(passed=True,frozen_forecast_sha256=sha,scorer_sha256=digest(Path(__file__).read_bytes()),
                source='Gross et al., doi:10.1038/s42003-022-03975-9',annotation_sha256=rna['GENES_SHA'],
                soft_scope='GSE152409 whole-cell poly(A) Kallisto five v24 DUSP6 transcript TPM sums',
                library_records=records,rna_groups=panels,rppa_hours=HOURS,pERK_RPPA_row=TARGET,pERK_log2_HGF_minus_PBS=observed,
                rppa_sha256=rppa['MATRIX_SHA256'],rppa_entity='syn20573132.1',rppa_specimens='PBS sid5–19; HGF sid65–79, A/B/C in chronological blocks of 3',
                metrics=assays,assumptions='RNA primary excludes 5nM-tagged filenames; single clean 48h PBS. L4 bulk pERK medians.',
                source_controls_overlap=True,confidence_intervals=False,fit=False)


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--forecast-sha256':raise SystemExit('--forecast-sha256 DIGEST')
    output=score(sys.argv[2])
    with (ROOT/OUT).open('x') as fp:json.dump(output,fp,sort_keys=True,allow_nan=False,separators=(',',':'))
