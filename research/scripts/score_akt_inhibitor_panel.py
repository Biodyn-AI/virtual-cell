"""Score registered AKT inhibitor RNA forecasts from original June Level 3 and Level 2 rows."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from math import isfinite,log2
from pathlib import Path
from statistics import mean,median

from extract_lincs_level2_drug_panels import SOURCE_SHA as LEVEL2_SOURCE,plate_centers
from extract_lincs_level3_wells import FIELDS,HEADER,NAME,SIZE,HashedInput,match_measurement_probes,select_rows
from forecast_akt_inhibitor_panel import DESIGNS,DONOR,OUTPUT,PLAN,ROSTER
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_rheb_ljp005 import SOURCE,plate_measurements

SEAL=RESULTS/'akt_inhibitor_broad_rna_registration.json.gz'
L3=RESULTS/'akt_inhibitor_broad_rna_held_level3.json.gz'
L2=RESULTS/'akt_inhibitor_broad_rna_held_level2.json.gz'


def verify():
    forecast=read_json(OUTPUT)
    require(forecast['donor_sha256']==sha(DONOR) and forecast['plan_sha256']==sha(PLAN) and
            forecast['recipient_design_sha256']=={s:sha(p) for s,p in DESIGNS.items()} and
            forecast['max_native_solver_delta']<1e-5,'Different donors, exposures or precision')
    return dict(forecast_sha256=sha(OUTPUT),roster_sha256=sha(ROSTER),well_sha256=forecast['recipient_design_sha256'],
                plan_sha256=sha(PLAN),scorer_sha256=sha(Path(__file__)),level3_sha256=SOURCE,level2_sha256=LEVEL2_SOURCE)


def summarize(observed,forecast,study):
    primary=float(forecast['primary_dose_uM'][study]);groups={}
    for subgroup in ('primary','primary_3h','primary_24h','all','3h','24h'):
        def eligible(key):
            hour,dose=key.split(':')
            return ((not subgroup.startswith('primary') or float(dose)==primary) and
                    (not subgroup.endswith('3h') or hour=='3') and (not subgroup.endswith('24h') or hour=='24'))
        filtered={g:{k:v for k,v in obs.items() if eligible(k)} for g,obs in observed.items()}
        summaries={}
        for panel,genes in forecast['panels'].items():
            enrolled=[g for g in genes if filtered.get(g)]
            if not enrolled:
                summaries[panel]=dict(n=0);continue
            errors={};plates={}
            for model,predictions in forecast['predictions'][study].items():
                errors[model]={g:mean(abs(predictions[g][k]-v['observed']) for k,v in filtered[g].items()) for g in enrolled}
                plates[model]={g:mean(abs(predictions[g][k]-x) for k,v in filtered[g].items() for x in v['plates'].values())
                               for g in enrolled}
            summaries[panel]=dict(n=len(enrolled),gene_mae=errors,mae={m:mean(values.values()) for m,values in errors.items()},
                individual_plate_mae={m:mean(values.values()) for m,values in plates.items()},
                gain_gt_0p01={m:sum(errors['constant'][g]-values[g]>.01 for g in enrolled) for m,values in errors.items()})
        groups[subgroup]=summaries
    return groups


def level3(path):
    forecasts=read_json(OUTPUT);genes={str(i):g for g,i in forecasts['gene_to_entrez'].items()}
    designs={s:read_json(p) for s,p in DESIGNS.items()}
    columns={w:c for d in designs.values() for w,c in d['columns'].items()}
    require(len(columns)==363,'Unexpected combined physical wells')
    with path.open('rb') as file:
        raw=HashedInput(file)
        with gzip.GzipFile(fileobj=raw) as stream:
            require(sha256(b''.join(stream.readline() for _ in range(14))).hexdigest()==HEADER,'Wrong June row coordinates')
            values,records,landmarks=select_rows(stream,22268,78980,genes,columns)
        require(raw.sha256.hexdigest()==SOURCE and raw.size==SIZE and landmarks==978,'Different original release')
    reports={}
    for study,design in designs.items():
        drug={'MK2206':'MK-2206','AKTi12':'AKT-inhibitor-1-2'}[study]
        obs={genes[e]:plate_measurements(design['wells'],v)[drug] for e,v in values.items()}
        reports[study]=dict(contrasts=obs,scores=summarize(obs,forecasts,study))
    return dict(seal_sha256=sha(SEAL),source_sha256=SOURCE,physical_rows=records,wells=values,studies=reports)


def level2(path):
    require(sha(path)==LEVEL2_SOURCE,'Different June raw landmark measurements')
    target=read_json(OUTPUT);genes={str(e):g for g,e in target['gene_to_entrez'].items()}
    designs={s:read_json(p) for s,p in DESIGNS.items()};registered={w:r for d in designs.values() for w,r in d['wells'].items()}
    signals={};physical={}
    with gzip.open(path,'rt') as f:
        require(f.readline().strip()=='#1.3' and f.readline().split()==['978','78980','11','11'],'Different Level 2 dimensions')
        head=[f.readline().rstrip('\r\n').split('\t') for _ in range(12)]
        require(head[0][:12]==FIELDS[:-1] and all(len(r)==78992 for r in head),'Different L2 columns')
        attrs={r[0].strip():r[12:] for r in head};ids={}
        for col,(plate,well) in enumerate(zip(attrs['det_plate'],attrs['det_well'])):
            name=plate+':'+well
            if name not in registered:continue
            expected=registered[name];drug=attrs['SM_Name'][col];hour=int(attrs['SM_Time'][col])
            dose=0. if drug=='DMSO' else float(attrs['SM_Dose'][col])
            require(name not in ids and expected==[plate,hour,drug,dose] and attrs['CL_Name'][col]=='MCF10A',
                    'Different L2/L3 physical experiment')
            ids[name]=col
        require(ids.keys()==registered.keys(),'Missing L2 wells')
        for line in f:
            row=line.rstrip('\r\n').split('\t',12);e=row[6];v=row[-1].split('\t')
            require(len(v)==78980 and e not in signals and row[11]=='1','Unexpected L2 physical landmark')
            signal={}
            for name,i in ids.items():
                value=float(v[i])
                if isfinite(value) and value>0:signal[name]=log2(value)
            signals[e]=signal
            if e in genes:physical[e]=dict(zip(FIELDS[:-1],row[:-1]))
    require(len(signals)==978 and set(physical)==set(genes),'Missing physical landmark')
    matched=match_measurement_probes(read_json(L3)['physical_rows'],physical);reports={}
    for study,design in designs.items():
        plates={}
        for w,(plate,hour,drug,dose) in design['wells'].items():
            p=plates.setdefault(plate,dict(DMSO=[],drug={},hours=hour))
            if drug=='DMSO':p['DMSO'].append(w)
            else:p['drug'][dose]=w
        center=plate_centers(signals,plates,{symbol:entrez for entrez,symbol in genes.items()});variants={}
        for kind in ('centered_log2_vs_vehicle','raw_log2_vs_vehicle'):
            per_gene=defaultdict(lambda:defaultdict(dict))
            for plate,records in center.items():
                for dose,r in records.items():
                    key=f'{plates[plate]["hours"]}:{dose}'
                    for entrez,value in r[kind].items():per_gene[genes[entrez]][key][plate]=value
            obs={g:{k:dict(observed=median(p.values()),plates=p) for k,p in rows.items()} for g,rows in per_gene.items()}
            variants[kind]=dict(contrasts=obs,scores=summarize(obs,target,study))
        reports[study]=dict(per_plate=center,variants=variants)
    return dict(seal_sha256=sha(SEAL),source_sha256=LEVEL2_SOURCE,level3_score_sha256=sha(L3),matched_probes=matched,studies=reports)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('action',choices=('seal','level3','level2'))
    cli.add_argument('--source',type=Path);cli.add_argument('--digest');args=cli.parse_args()
    if args.action=='seal':save(SEAL,verify())
    else:
        require(sha(SEAL)==args.digest and verify()==read_json(SEAL),'Different signed enrollment')
        if args.action=='level3':save(L3,level3(args.source))
        else:save(L2,level2(args.source))
