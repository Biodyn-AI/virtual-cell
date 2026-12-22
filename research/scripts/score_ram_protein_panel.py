"""Adjudicate the four nuclear protein readouts and a retrospective adaptive-MYC replay."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite,log2
from pathlib import Path
from statistics import mean,median
import xml.etree.ElementTree as ET
import zipfile
from forecast_ram_nuclear_myc import ROOT,parse_treatment
from forecast_ram_protein_panel import ADAPTIVE,PLAN,EXPECTED
from review_lincs_level3 import read_archive
from score_ram_nuclear_myc import forecast_key,model_contrast,signed,TAG,HEADERS,WORKBOOK,METADATA,STRUCTURE

FIXED='d313da569f0f9dfd569c77d4076f064c1942e0b42ed252c4856917e72583c3cd'
COORDINATES={'EGR1':('A',0),'ppERKnuc':('B',1),'cJun':('C',2),'cMyc':('D',3),'cFos':('F',5),'FRA1':('H',7)}


def paired_two_four(observed):
    pairs={}
    for (dose,ex,h),days in observed.items():
        if dose>0 and ex==16 and h==2:
            later=observed.get((dose,16.,4.),{})
            for day in days.keys()&later.keys():
                pairs[day,dose]=later[day]-days[day]
    return pairs


def seal():
    files={};errors={}
    for arm in ('parent','adaptive'):
        pair=[]
        for suffix in ('','_tight'):
            path=ROOT/f'results/ram_nuclear_panel_{arm}{suffix}.json.gz'
            records,digest=read_archive(path)
            if (records['plan_sha256']!=sha256(PLAN.read_bytes()).hexdigest() or records['arm']!=arm or records['nuclear_moieties']!=EXPECTED
                or arm=='adaptive' and records['model_sha256']!=ADAPTIVE):
                raise ValueError('Different nuclear or adaptive enrollment')
            pair.append({forecast_key(r):r['nM'] for r in records['predictions']})
            files[path.name]=digest
        if len(pair[0])!=126 or pair[0].keys()!=pair[1].keys():
            raise ValueError('Incomplete numerical replay')
        worst={g:max(abs(row[g]-pair[1][key][g])/(1e-8+.001*abs(row[g])) for key,row in pair[0].items()) for g in next(iter(pair[0].values()))}
        if max(worst.values())>1:
            raise ValueError('Nonconverged model '+str(worst))
        errors[arm]=worst
    return dict(forecast_sha256=files,tolerance_scaled_errors=errors,plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                scorer_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def recover_wells(source,cache,known):
    from read_ram_benchmark_v1 import CORE,MetadataRows,_parse_member,sha
    tx=cache/'df_tx_MCF10A.xlsx'; census=cache/'structural_metadata.json'
    antibody=source/'df_ETGs_MCF10A.xlsx'
    if (sha(tx),sha(census),sha(antibody))!=(METADATA,STRUCTURE,WORKBOOK):
        raise ValueError('Changed registered workbooks')
    facts=json.loads(census.read_bytes())['tx']
    with zipfile.ZipFile(tx) as z:
        strings=CORE.SharedStrings();_parse_member(z,'xl/sharedStrings.xml',strings,CORE.LIMITS['metadata_XML_bytes'],lambda:None)
        handler=MetadataRows(strings.values);_parse_member(z,facts['sheet_path'],handler,CORE.LIMITS['metadata_XML_bytes'],lambda:None)
        found=handler.finish()
        if any(found[k]!=facts[k] for k in ('groups','data_rows','row_ID_SHA256','ordered_tx_metadata_SHA256')):
            raise ValueError('Changed treatment metadata')
    wells=defaultdict(lambda:{g:[] for g in COORDINATES})
    with zipfile.ZipFile(antibody) as z:
        shared=ET.fromstring(z.read('xl/sharedStrings.xml')).findall(TAG+'si')
        with z.open('xl/worksheets/sheet1.xml') as stream:
            n=0
            for _,row in ET.iterparse(stream,events=['end']):
                if row.tag!=TAG+'row':
                    continue
                n+=1
                if row.get('r')!=str(n):
                    raise ValueError('Noncontiguous antibody row')
                if n==1:
                    if [''.join(shared[int(c.findtext(TAG+'v'))].itertext()) for c in row]!=HEADERS:
                        raise ValueError('Different antibody labels')
                else:
                    k=handler.row_map[n-2]
                    if (k[0],k[1]) in known:
                        # Locate by literal address so a missing cell cannot shift all later channels.
                        cells={c.get('r'):c for c in row}
                        for g,(letter,i) in COORDINATES.items():
                            c=cells.get(letter+str(n))
                            if c is None or c.findtext(TAG+'v') in ('',None):
                                continue
                            if c.get('t','n')!='n' or c.find(TAG+'f') is not None:
                                raise ValueError('Unexpected nuclear signal type')
                            val=float(c.findtext(TAG+'v'))
                            if isfinite(val):
                                wells[k][g].append(val)
                row.clear()
        if n!=len(handler.row_map)+1:
            raise ValueError('Cell row count changed')
    medians={k:{g:median(v) if v else None for g,v in obj.items()} for k,obj in wells.items()}
    ledger=[]
    for (d,w,t),obj in wells.items():
        registered=known[d,w]
        if registered['treatment']!=t or any(medians[d,w,t][g]!=registered['medians'][g] for g in ('cMyc','ppERKnuc')):
            raise ValueError('Original independent MYC/pERK well reference failed')
        ledger.append(dict(day=d,well=w,label=t,medians=medians[d,w,t],
                           missing={g:registered['cells']-len(v) for g,v in obj.items()},
                           nonpositive={g:sum(x<=0 for x in v) for g,v in obj.items()}))
    if len(ledger)!=len(known):
        raise ValueError('Not all registered wells found')
    return medians,ledger


def observed_folds(wells,pool):
    cells=defaultdict(list)
    for (day,well,label),v in wells.items():
        parsed=parse_treatment(label)
        if parsed and v[pool] is not None:
            cells[day,parsed].append(v[pool])
    obs=defaultdict(dict);unable=[]
    for (d,(dose,ex,h)),v in cells.items():
        if not dose and not h:
            continue
        ref=(dose,ex,0.) if h else (0.,16.,0.)
        if (d,ref) not in cells:
            continue
        a,b=median(v),median(cells[d,ref])
        if min(a,b)>0:
            obs[dose,ex,h][d]=log2(a/b)
        else:
            unable.append([d,dose,ex,h])
    return obs,unable


def analyze(source,cache,expected):
    seal_path=ROOT/'results/ram_nuclear_panel_lock.json'
    if sha256(seal_path.read_bytes()).hexdigest()!=expected or json.loads(seal_path.read_bytes())!=seal():
        raise ValueError('Different panel simulation seal')
    fixed,_=read_archive(ROOT/'results/ram_nuclear_myc_transfer.json.gz',FIXED)
    known={(w['day'],w['well']):w for w in fixed['registered_wells']}
    wells,ledger=recover_wells(source,cache,known)
    native={}
    for arm in ('parent','adaptive'):
        src,_=read_archive(ROOT/f'results/ram_nuclear_panel_{arm}_tight.json.gz')
        native[arm]={forecast_key(r):r['nM'] for r in src['predictions']}
    for label in ('half','full'):
        src,_=read_archive(ROOT/f'results/ram_nuclear_{label}_tight.json.gz')
        native[label]={forecast_key(r):r['nM'] for r in src['predictions']}
    scores={};measured={}
    for g in COORDINATES:
        obs,unavailable=observed_folds(wells,g)
        pairs=paired_two_four(obs)
        measured[g]=dict(by_condition=[dict(dose=d,EGF_h=e,PD_h=h,days=v) for (d,e,h),v in obs.items()],
                         unavailable=unavailable,paired={f'{d}|{z}':v for (d,z),v in pairs.items()},
                         per_day={d:median(v for (j,z),v in pairs.items() if j==d) for d in sorted({k[0] for k in pairs})})
        for arm,amounts in native.items():
            if g not in next(iter(amounts.values())):
                continue
            pd=[(k,v) for k,v in obs.items() if k[2]]
            stimulation=[(k,v) for k,v in obs.items() if not k[2]]
            windows={'PD':pd,'EGF':stimulation,'PD_no_EGF':[(k,v) for k,v in pd if not k[0]],
                     'PD_positive_EGF':[(k,v) for k,v in pd if k[0]]}
            windows.update({f'PD_{h}h':[(k,v) for k,v in pd if k[2]==h] for h in (1,2,4)})
            windows.update({f'EGF_{h}h':[(k,v) for k,v in stimulation if k[1]==h] for h in (1.5,6,16)})
            for name,subset in windows.items():
                for level in ([.1,.5,0.] if name.startswith('PD') else [1.]):
                    errors=[];signs=0;mag_zero=[];account=0;day_errors=defaultdict(list)
                    for (dose,ex,h),days in subset:
                        a=amounts[16.,dose,ex,h,level][g];b=amounts[16.,dose,ex,0.,1.][g] if h else amounts[16.,0.,16.,0.,1.][g]
                        direction,p=model_contrast(a,b,g);value=median(days.values())
                        if direction is not None:
                            signs+=direction==signed(value);account+=1
                        if p is not None:
                            errors.append(abs(value-p));mag_zero.append(abs(value))
                            for d,y in days.items():
                                day_errors[d].append(abs(y-p))
                    scores[f'{g}|{arm}|{name}|{level}']=dict(mae=mean(errors) if errors else None,constant=mean(mag_zero) if mag_zero else None,
                          sign_correct=signs,sign_eligible=account,log2_eligible=len(errors),
                          by_day_mae={d:mean(v) for d,v in day_errors.items()})
            predicted={k:model_contrast(amounts[16.,k[1],16.,4.,.1][g],amounts[16.,k[1],16.,2.,.1][g],g)[1] for k in pairs}
            eligible=[k for k in pairs if predicted[k] is not None]
            scores[f'{g}|{arm}|2_to_4h']=dict(n=len(eligible),measured_median=median(pairs[k] for k in eligible),
                         predicted_median=median(predicted[k] for k in eligible),mae=mean(abs(pairs[k]-predicted[k]) for k in eligible),
                         constant=mean(abs(pairs[k]) for k in eligible),sign_correct=sum(signed(pairs[k])==signed(predicted[k]) for k in eligible),
                         predicted={f'{d}|{z}':v for (d,z),v in predicted.items()})
    if abs(scores['cMyc|full|PD|0.1']['mae']-fixed['summaries']['full|cMyc|PD_all|all|0.1']['model_mae'])>1e-12:
        raise ValueError('Known original MYC forecast did not rescore')
    return dict(seal_sha256=expected,well_census=ledger,observations=measured,prediction_scores=scores)


if __name__=='__main__':
    from score_flat90_transfer import RESULTS,save
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('phase',choices=['seal','score'])
    cli.add_argument('--source',type=Path);cli.add_argument('--cache',type=Path);cli.add_argument('--seal-sha')
    args=cli.parse_args()
    if args.phase=='seal':
        save(RESULTS/'ram_nuclear_panel_lock.json',seal())
    else:
        save(RESULTS/'ram_nuclear_four_proteins_adaptive_myc.json.gz',analyze(args.source,args.cache,args.seal_sha))
