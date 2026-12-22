"""Register and score a separate six-dose MK-2206 challenge using physical CDKN1B landmarks."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import mean

from extract_lincs_level3_wells import HEADER,NAME,SIZE,HashedInput,select_rows
from forecast_cdkn1b_akt import PLAN,DRUG_FIT,GENE_FIT,excess_area
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_rheb_ljp005 import SOURCE,plate_measurements

DESIGN=RESULTS/'cdkn1b_mk2206_broad_design.json.gz'
SEAL=RESULTS/'cdkn1b_mk2206_forecast_seal.json.gz'
SCORE=RESULTS/'cdkn1b_mk2206_held_rna.json.gz'
LOCALIZATION=PLAN.with_name('CDKN1B_FOXO_LOCALIZATION_SENSITIVITY.md')


def nuclear_fraction(log10_cn,volume_ratio):
    require(volume_ratio>0,'Invalid compartment volume ratio')
    return 1/(1+volume_ratio*10**log10_cn)


def localization_scale():
    drug=read_json(DRUG_FIT);minutes=drug['minutes']
    obs=drug['observed']['medians']['FOXO3a']
    simulated=drug['estimates']['released']['forecast']['outputs']['IGF1']
    pairs={'observed':(obs['IGF1_MK2206'],obs['IGF1_vehicle']),
           'simulated':(simulated['FOXO_log10_CN'],drug['vehicle']['outputs']['IGF1']['FOXO_log10_CN'])}
    periods={}
    for clock in (60,180,240):
        end=minutes.index(clock)+1;areas={}
        for label,(treated,vehicle) in pairs.items():
            response=[log2(nuclear_fraction(t,3.)/nuclear_fraction(v,3.)) for t,v in zip(treated,vehicle)]
            areas[label]=excess_area(minutes[:end],response[:end],[0.]*end)
        require(min(areas.values())>0,'Nonpositive inhibitor effect on IGF1-conditioned nuclear fraction')
        periods[str(clock)]=dict(areas=areas,observed_over_model=areas['observed']/areas['simulated'])
    return dict(plan_sha256=sha(LOCALIZATION),periods=periods,primary_factor=periods['180']['observed_over_model'])


def register(directory):
    header=directory/(NAME+'.metadata.gz')
    with gzip.open(header,'rt') as source:
        rows=list(csv.reader(source,delimiter='\t'))
    require(rows[1]==['22268','78980','12','11'] and len(rows)==14,'Wrong original release')
    meta={r[0].strip():r[13:] for r in rows[2:]}
    instances=directory/'GSE70138_Broad_LINCS_inst_info_2017-03-06.txt.gz'
    with gzip.open(instances,'rt') as source:
        indexed={(r['det_plate'],r['det_well']):r for r in csv.DictReader(source,delimiter='\t') if r['cell_id']=='MCF10A'}
    geneinfo=directory/'GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz'
    with gzip.open(geneinfo,'rt') as source:
        gene,=[r for r in csv.DictReader(source,delimiter='\t') if r['pr_gene_symbol']=='CDKN1B']
    require(gene['pr_gene_id']=='1027' and gene['pr_is_lm']=='1','CDKN1B not directly measured')
    wells={};positions={}
    for idx,plate in enumerate(meta['det_plate']):
        code=meta['SM_LINCS_ID'][idx]
        if not plate.startswith('LJP006_MCF10A_') or code not in ('BRD-K68065987','DMSO'):
            continue
        physical=plate,meta['det_well'][idx];inst=indexed[physical];name=':'.join(physical)
        drug='DMSO' if code=='DMSO' else 'MK-2206'
        hour=int(meta['SM_Time'][idx]);dose=0. if drug=='DMSO' else float(meta['SM_Dose'][idx])
        require(inst['pert_id']==code and meta['SM_Name'][idx]==drug==inst['pert_iname'] and
                meta['CL_Name'][idx]=='MCF10A' and float(inst['pert_time'])==hour and name not in wells and
                (drug=='DMSO' or (abs(dose-float(inst['pert_dose']))<.011 and meta['SM_Dose_Unit'][idx]=='um' and
                inst['pert_dose_unit']=='um')),'Contradictory physical drug record')
        wells[name]=[plate,hour,drug,dose];positions[name]=idx
    require(Counter(w[2] for w in wells.values())=={'DMSO':153,'MK-2206':36},'Different recipient well selection')
    return dict(wells=wells,columns=positions,landmark=gene,source_sha256=SOURCE,
                metadata_sha256={p.name:sha(p) for p in (header,instances,geneinfo)},plan_sha256=sha(PLAN))


def forecast_path(variant,grade):
    return RESULTS/f'cdkn1b_mk2206_{variant}_{grade}.json.gz'


def freeze():
    variants={};max_errors={}
    for variant in ('native','candidate'):
        paths=[forecast_path(variant,gr) for gr in ('tight','standard')]
        high,ordinary=map(read_json,paths)
        require(high['drug_sha256']==ordinary['drug_sha256']==sha(DRUG_FIT) and high['gene_sha256']==ordinary['gene_sha256']==sha(GENE_FIT)
                and high['plan_sha256']==ordinary['plan_sha256']==sha(PLAN) and high['model_sha256']==ordinary['model_sha256'] and
                high['minutes']==ordinary['minutes']==[0,180,1440],'Different receptor or RNA conditions')
        differences=[]
        for source,doses in high['forecasts'].items():
            for dose,values in doses.items():
                reference=ordinary['forecasts'][source][dose]
                require(len(values)==len(reference)==3 and values[0]==reference[0]==0.,'Invalid timed contrast')
                differences.extend(abs(a-b) for a,b in zip(values,reference))
        max_errors[variant]=max(differences);require(max_errors[variant]<1e-5,'Unstable RNA integration')
        variants[variant]={p.name:sha(p) for p in paths}
    return dict(design_sha256=sha(DESIGN),variants=variants,max_errors=max_errors,scorer_sha256=sha(Path(__file__)),
                localization=localization_scale(),
                plan_sha256=sha(PLAN),gene_fit_sha256=sha(GENE_FIT),drug_fit_sha256=sha(DRUG_FIT))


def score(directory):
    design=read_json(DESIGN);require(register(directory)==design,'Held physical design differs')
    with (directory/NAME).open('rb') as source:
        compressed=HashedInput(source)
        with gzip.GzipFile(fileobj=compressed) as stream:
            require(sha256(b''.join(stream.readline() for _ in range(14))).hexdigest()==HEADER,'Different original columns')
            signals,records,landmarks=select_rows(stream,22268,78980,{'1027':'CDKN1B'},design['columns'])
        require(compressed.size==SIZE and compressed.sha256.hexdigest()==SOURCE and landmarks==978,'Different original matrix')
    observed=plate_measurements(design['wells'],signals['1027'])['MK-2206']
    forecasts={'constant':{k:0. for k in observed}}
    for variant in ('native','candidate'):
        model=read_json(forecast_path(variant,'tight'))
        for exposure,doses in model['forecasts'].items():
            curve={}
            for condition in observed:
                hour,dose=condition.split(':');idx=model['minutes'].index(60*int(hour))
                curve[condition]=doses[dose][idx]
            forecasts[variant+'_'+exposure]=curve
    scale=read_json(SEAL)['localization']['primary_factor']
    forecasts['localization_scaled']={k:forecasts['native_calibrated'][k]+scale*(forecasts['candidate_calibrated'][k]-
                                     forecasts['native_calibrated'][k]) for k in observed}
    summaries={}
    for label,keys in [('primary_3h_10uM',['3:10.0']),('24h_10uM',['24:10.0']),
                       ('3h',[k for k in observed if k.startswith('3:')]),('24h',[k for k in observed if k.startswith('24:')]),
                       ('all',list(observed))]:
        summaries[label]={arm:dict(mae=mean(abs(estimated[k]-observed[k]['observed']) for k in keys),
                    individual_plate_mae=mean(abs(estimated[k]-value) for k in keys for value in observed[k]['plates'].values()))
                    for arm,estimated in forecasts.items()}
    return dict(seal_sha256=sha(SEAL),full_matrix_sha256=SOURCE,row=records['1027'],physical_wells=signals['1027'],
                plate_contrasts=observed,forecasts=forecasts,scores=summaries)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('register','seal','score'));cli.add_argument('--directory',type=Path)
    cli.add_argument('--digest');args=cli.parse_args()
    if args.action=='register':
        save(DESIGN,register(args.directory))
    elif args.action=='seal':
        save(SEAL,freeze())
    else:
        require(sha(SEAL)==args.digest and read_json(SEAL)==freeze(),'Changed signed forecasting cohort')
        save(SCORE,score(args.directory))
