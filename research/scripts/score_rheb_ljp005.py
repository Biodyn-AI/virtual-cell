"""Enroll and score original June LJP005 physical-well RHEB measurements against frozen forecasts."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
from hashlib import sha256
from pathlib import Path
from statistics import mean,median

from audit_rheb_rsk3_observations import robust_interval
from extract_lincs_level3_wells import HEADER,NAME,SIZE,HashedInput,select_rows
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha

DRUGS=('PD-0325901','PD-184352','trametinib')
FROZEN='9c3039234d1d50621d65ac7fe52b6867189d14f93dbe2f544331160710b30104'
SOURCE='fc7c0eed936dd62d55bd4577b241d27995e833a1371b2a50ab71e64246aaf8ff'
FREEZE=RESULTS/'rheb_ljp005_held_registration.json.gz'


def register(directory):
    header=directory/(NAME+'.metadata.gz')
    with gzip.open(header,'rt') as stream:
        rows=list(csv.reader(stream,delimiter='\t'))
    require(rows[1]==['22268','78980','12','11'] and len(rows)==14,'Different original June L1000 design')
    features={r[0].strip():r[13:] for r in rows[2:]}
    instances=directory/'GSE70138_Broad_LINCS_inst_info_2017-03-06.txt.gz'
    info=directory/'GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz'
    with gzip.open(info,'rt') as stream:
        identities={r['pr_gene_symbol']:[r['pr_gene_id'],r['pr_is_lm']] for r in csv.DictReader(stream,delimiter='\t')
                    if r['pr_gene_symbol'] in ('RHEB','RPS6KA2')}
    require(identities=={'RHEB':['6009','1'],'RPS6KA2':['6196','0']},'Unexpected direct-gene status')
    with gzip.open(instances,'rt') as stream:
        metadata={(r['det_plate'],r['det_well']):r for r in csv.DictReader(stream,delimiter='\t') if r['cell_id']=='MCF10A'}
    wells={};positions={};unmatched=[]
    for col,plate in enumerate(features['det_plate']):
        drug=features['SM_Name'][col]
        if not plate.startswith('LJP005_MCF10A_') or drug not in (*DRUGS,'DMSO'):
            continue
        key=plate,features['det_well'][col]
        name=':'.join(key)
        if key not in metadata:
            unmatched.append(dict(well=name,treatment=drug))
            continue
        row=metadata[key];hour=int(features['SM_Time'][col])
        require(row['pert_iname']==drug and float(row['pert_time'])==hour and hour in (3,24) and
                row['pert_id']==features['SM_LINCS_ID'][col] and name not in wells,'Inconsistent treatment metadata')
        dose=float(features['SM_Dose'][col]) if drug!='DMSO' else 0.
        require(drug=='DMSO' or (abs(dose-float(row['pert_dose']))<.011 and
                features['SM_Dose_Unit'][col]=='um' and row['pert_dose_unit']=='um'),'Dose units or concentration differ')
        wells[name]=[plate,hour,drug,dose];positions[name]=col
    require(Counter(w[2] for w in wells.values())=={'DMSO':142,'PD-184352':36,'PD-0325901':35,'trametinib':29},
            'Physical enrollment differs')
    forecast=RESULTS/'rheb_delayed_response_tight.json.gz'
    require(sha(forecast)==FROZEN,'RHEB forecast changed')
    return dict(wells=wells,columns=positions,unmatched_june=unmatched,landmarks=identities,source_sha256=SOURCE,
                metadata_sha256={p.name:sha(p) for p in (header,instances,info)},forecast_sha256=FROZEN,
                plan_sha256=sha(ROOT/'docs/RHEB_RSK3_RNA_TRANSFER_PLAN.md'))


def plate_measurements(wells,signals):
    controls=defaultdict(list);treated=defaultdict(dict)
    for name,(plate,hour,drug,dose) in wells.items():
        if drug=='DMSO':
            controls[plate].append(signals[name])
        else:
            key=drug,hour,dose
            require(plate not in treated[key],'Duplicate dose on one enrolled plate')
            treated[key][plate]=signals[name]
    observed=defaultdict(dict)
    for (drug,hour,dose),intensity in sorted(treated.items()):
        contrasted={p:x-median(controls[p]) for p,x in intensity.items()}
        observed[drug][f'{hour}:{dose}']=dict(observed=median(contrasted.values()),plates=contrasted,
            all_plates_strict_improvement_log2=robust_interval(list(contrasted.values())))
    return observed


def score(directory):
    registered=register(directory)
    require(read_json(FREEZE)==registered,'Frozen design differs')
    with (directory/NAME).open('rb') as source:
        raw=HashedInput(source)
        with gzip.GzipFile(fileobj=raw) as stream:
            require(sha256(b''.join(stream.readline() for _ in range(14))).hexdigest()==HEADER,'June column metadata changed')
            values,records,landmarks=select_rows(stream,22268,78980,{'6009':'RHEB'},registered['columns'])
        require(raw.size==SIZE and raw.sha256.hexdigest()==SOURCE and landmarks==978,'Original compressed cohort differs')
    observed=plate_measurements(registered['wells'],values['6009'])
    model=read_json(RESULTS/'rheb_delayed_response_tight.json.gz')['studies']
    forecasts={name:dict(zip((0,3,24),scenarios['Broad']['log2']['MEK'])) for name,scenarios in model.items()}
    forecasts['constant']={0:0.,3:0.,24:0.}
    historical=read_json(RESULTS/'lincs_mek_drug_response.json.gz')['drugs']
    panels={**{drug:{k:r['observed'] for k,r in rows.items()} for drug,rows in observed.items()},
            **{'LJP006_'+drug:r['measured_log2']['RHEB'] for drug,r in historical.items()}}
    scores={}
    for drug,rows in panels.items():
        output={}
        for label,hours in [('3h',[3]),('24h',[24]),('all',[3,24])]:
            selected=[(int(k.split(':')[0]),v) for k,v in rows.items() if int(k.split(':')[0]) in hours]
            output[label]=dict(n=len(selected),mae={name:mean(abs(p[h]-v) for h,v in selected) for name,p in forecasts.items()})
        scores[drug]=output
    return dict(registration_sha256=sha(FREEZE),forecast_sha256=FROZEN,original_sha256=SOURCE,
                original_sha512=raw.sha512.hexdigest(),row=records['6009'],wells=values['6009'],observed=observed,
                forecasts=forecasts,scores=scores,retrospective_sha256=sha(RESULTS/'lincs_mek_drug_response.json.gz'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['freeze','score']);cli.add_argument('directory',type=Path)
    args=cli.parse_args()
    if args.action=='freeze':
        save(FREEZE,register(args.directory))
    else:
        save(RESULTS/'rheb_ljp005_held_score.json.gz',score(args.directory))
