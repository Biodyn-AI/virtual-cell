"""Adjudicate fixation-endpoint nuclear MYC and pERK against sealed full-cell simulations."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path
from statistics import mean,median
import xml.etree.ElementTree as ET
import zipfile
from forecast_ram_nuclear_myc import ROOT,DOSES,PLAN,parse_treatment

TAG='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
WORKBOOK='d8f15f66f9080e09f5d9a42a83aa7a79451a61f47da828b0ac749767425ddab4'
METADATA='b7930748c5544bfe3bd8508fb15676d77f761175b4737f7056c1b4ba28cd7eee'
STRUCTURE='97c8601d219c55333b97e94e56c8eda86cb246f2f57808fd8bc6105c1087da86'
HEADERS=['EGR1_nuc','PERK_nuc','cJun_nuc','cMyc_nuc','pcFos_nuc','cFos_nuc','pRB_nuc','FRA1_nuc']


def signed(x):
    return (x>0)-(x<0)


def model_contrast(treated,reference,pool):
    if pool=='ppERKnuc' and min(treated,reference)<=1e-12:
        if max(treated,reference)<=1e-12:
            return None,None
        return signed(treated-reference),None
    ratio=log2(treated/reference)
    return signed(ratio),ratio


def contrasts(wells,pool):
    samples=defaultdict(list)
    for (day,well,label),row in wells.items():
        condition=parse_treatment(label)
        if condition:
            samples[(day,condition)].append(row[pool])
    obs=defaultdict(dict)
    for (day,(dose,egf,pd)),values in samples.items():
        if not dose and not pd:
            continue
        reference=(dose,egf,0.) if pd else (0.,16.,0.)
        if (day,reference) in samples:
            obs[(dose,egf,pd)][day]=log2(median(values)/median(samples[day,reference]))
    return obs


def nuclear_wells(antibody,tx,structure):
    from read_ram_benchmark_v1 import CORE, MetadataRows, _parse_member,sha
    if (sha(antibody),sha(tx),sha(structure))!=(WORKBOOK,METADATA,STRUCTURE):
        raise ValueError('Different deposited antibody, treatment or structural source')
    facts=json.loads(structure.read_bytes())['tx']
    with zipfile.ZipFile(tx) as workbook:
        strings=CORE.SharedStrings()
        _parse_member(workbook,'xl/sharedStrings.xml',strings,CORE.LIMITS['metadata_XML_bytes'],lambda:None)
        handler=MetadataRows(strings.values)
        _parse_member(workbook,facts['sheet_path'],handler,CORE.LIMITS['metadata_XML_bytes'],lambda:None)
        parsed=handler.finish()
        if any(parsed[k]!=facts[k] for k in ('data_rows','row_ID_SHA256','ordered_tx_metadata_SHA256','groups')):
            raise ValueError('Treatment rows disagree with verified structural census')
        roster=handler.row_map
    well_values=defaultdict(lambda:{'ppERKnuc':[],'cMyc':[]})
    with zipfile.ZipFile(antibody) as workbook:
        strings=ET.fromstring(workbook.read('xl/sharedStrings.xml')).findall(TAG+'si')
        with workbook.open('xl/worksheets/sheet1.xml') as stream:
            row_count=0
            for _,row in ET.iterparse(stream,events=['end']):
                if row.tag!=TAG+'row':
                    continue
                row_count+=1
                if row.get('r')!=str(row_count):
                    raise ValueError('Noncontiguous antibody row sequence')
                if row_count==1:
                    headers=[''.join(strings[int(c.findtext(TAG+'v'))].itertext()) for c in row]
                    if headers!=HEADERS:
                        raise ValueError('Unexpected antibody channels')
                else:
                    key=roster[row_count-2]
                    if parse_treatment(key[2]):
                        for index,name,column in [(1,'ppERKnuc','B'),(3,'cMyc','D')]:
                            cell=row[index]
                            if cell.get('r')!=column+str(row_count) or cell.get('t','n')!='n' or cell.find(TAG+'f') is not None:
                                raise ValueError('Ambiguous antibody coordinate or type')
                            value=float(cell.findtext(TAG+'v'))
                            if not isfinite(value) or value<=0:
                                raise ValueError('Unsupported deposited nuclear intensity')
                            well_values[key][name].append(value)
                row.clear()
        if row_count!=len(roster)+1:
            raise ValueError('Antibody/treatment cardinality mismatch')
    medians={k:{p:median(v) for p,v in row.items()} for k,row in well_values.items()}
    counts={k:len(v['cMyc']) for k,v in well_values.items()}
    for (day,well,label),n in counts.items():
        if n!=facts['groups'][f'{day}|{well}|{label}']:
            raise ValueError('Cell count in a registered well changed')
    return medians,counts


def read_gz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def forecast_key(row):
    return tuple(row[k] for k in ['clock','ng_ml','egf_hours','pd_hours','residual'])


def seal():
    out=ROOT/'results'
    comparison={}
    sources={}
    for arm in ['parent','full','half']:
        files=[out/f'ram_nuclear_{arm}{s}.json.gz' for s in ('','_tight')]
        standard,tight=map(read_gz,files)
        if any(a['arm']!=arm or a['plan_sha256']!=sha256(PLAN.read_bytes()).hexdigest() for a in (standard,tight)):
            raise ValueError('Different model or predeclared assay')
        left={forecast_key(r):r['nM'] for r in standard['predictions']}
        right={forecast_key(r):r['nM'] for r in tight['predictions']}
        if left.keys()!=right.keys() or len(left)!=len(tight['predictions']):
            raise ValueError('Incomplete or duplicate simulation registration')
        difference={p:max(abs(a[p]-right[k][p])/(1e-8+.001*abs(a[p])) for k,a in left.items()) for p in next(iter(left.values()))}
        if max(difference.values())>1:
            raise ValueError('Standard/tight trajectories differ numerically '+str(difference))
        comparison[arm]=difference
        sources.update({f.name:sha256(f.read_bytes()).hexdigest() for f in files})
    return dict(sources=sources,standard_tight_scaled_difference=comparison,raw_if_sha256=WORKBOOK,tx_sha256=METADATA,
                structure_sha256=STRUCTURE,scorer_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def score(source,cache,certificate):
    if sha256((ROOT/'results/ram_nuclear_forecast_seal.json').read_bytes()).hexdigest()!=certificate:
        raise ValueError('Different forecast lock')
    if json.loads((ROOT/'results/ram_nuclear_forecast_seal.json').read_bytes())!=seal():
        raise ValueError('Forecast sources changed')
    values,counts=nuclear_wells(source/'df_ETGs_MCF10A.xlsx',cache/'df_tx_MCF10A.xlsx',cache/'structural_metadata.json')
    rows=[]
    for arm in ['parent','full','half']:
        archive=read_gz(ROOT/f'results/ram_nuclear_{arm}_tight.json.gz')
        predictions={forecast_key(row):row['nM'] for row in archive['predictions']}
        for pool in ('cMyc','ppERKnuc'):
            measured=contrasts(values,pool)
            for (dose,exposure,hours),days in measured.items():
                for clock in ([16.,15.9,16.1] if dose==10 and exposure==16 else [16.]):
                    for activity in ([.1,.5,0.] if hours else [1.]):
                        numerator=predictions[clock,dose,exposure,hours,activity][pool]
                        if hours:
                            denom=predictions[clock,dose,exposure,0.,1.][pool]
                        else:
                            # Same imaging-medium endpoint at 20h post wash in each clock scenario.
                            denom=predictions[16.,0.,16.,0.,1.][pool]
                        direction,forecast=model_contrast(numerator,denom,pool)
                        row=dict(arm=arm,pool=pool,ng_ml=dose,egf_h=exposure,pd_h=hours,clock=clock,residual=activity,
                                 predicted_log2=forecast,predicted_sign=direction,days=days)
                        rows.append(row)
    windows={'PD_all':lambda d:d['pd_h']>0,'PD_EGF':lambda d:d['pd_h']>0 and d['ng_ml']>0,
             'PD_no_EGF':lambda d:d['pd_h']>0 and d['ng_ml']==0,
             'EGF_all':lambda d:d['pd_h']==0}
    for h in (1,2,4):
        windows[f'PD_{h}h']=lambda d,h=h:d['pd_h']==h
    for h in (1.5,6,16):
        windows[f'EGF_{h}h']=lambda d,h=h:d['pd_h']==0 and d['egf_h']==h
    summary={}
    for arm in ['parent','full','half']:
        for pool in ('cMyc','ppERKnuc'):
            for name,rule in windows.items():
                for dayset,allowed in [('all',{1,2,3}),('days23',{2,3})]:
                    for level in ([.1,.5,0.] if name.startswith('PD') else [1.]):
                        group=[r for r in rows if r['arm']==arm and r['pool']==pool and r['clock']==16 and r['residual']==level
                               and rule(r) and set(r['days'])&allowed]
                        if not group:
                            continue
                        obs=[median(v for k,v in r['days'].items() if k in allowed) for r in group]
                        pairs=[(o,r['predicted_log2']) for o,r in zip(obs,group) if r['predicted_log2'] is not None]
                        summary[f'{arm}|{pool}|{name}|{dayset}|{level}']=dict(conditions=len(group),
                               measured_median=median(obs),predicted_median=median([p for _,p in pairs]) if pairs else None,
                               log2_eligible=len(pairs),constant_mae=mean(abs(o) for o,_ in pairs) if pairs else None,
                               model_mae=mean(abs(o-p) for o,p in pairs) if pairs else None,
                               sign_correct=sum(signed(o)==r['predicted_sign'] for o,r in zip(obs,group)),
                               sign_eligible=sum(r['predicted_sign'] is not None for r in group))
    ledger=[dict(day=d,well=w,treatment=t,cells=counts[d,w,t],medians=row) for (d,w,t),row in sorted(values.items())]
    return dict(sha256_forecast_seal=certificate,registered_wells=ledger,conditions=rows,summaries=summary)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=['seal','score']);cli.add_argument('--source',type=Path)
    cli.add_argument('--cache',type=Path);cli.add_argument('--certificate')
    args=cli.parse_args()
    if args.phase=='seal':
        body=json.dumps(seal(),sort_keys=True,indent=2).encode()+b'\n'
        target=ROOT/'results/ram_nuclear_forecast_seal.json'
    else:
        body=gzip.compress(json.dumps(score(args.source,args.cache,args.certificate),sort_keys=True,
                              separators=(',',':'),allow_nan=False).encode(),mtime=0)
        target=ROOT/'results/ram_nuclear_myc_transfer.json.gz'
    if target.exists() and target.read_bytes()!=body:
        raise ValueError('Different saved Ram result already exists')
    target.write_bytes(body)
    print(sha256(body).hexdigest(),target)
