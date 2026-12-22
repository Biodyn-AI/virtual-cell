"""Register the receptor-calibrated MCF10A dose-response forecast and matched landmark wells."""
import argparse
from collections import defaultdict
import csv
import gzip
from math import isfinite
from pathlib import Path

from audit_egfr_cell_mixture import mixed_log2
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

DOSES=(.04,.12,.37,1.11,3.33,10.)
ROSTER=RESULTS/'flat90_gupta_stock_freeze.json'
PLAN=ROOT/'docs/LINCS_GEFITINIB_DOSE_PROTOCOL.md'
FREEZE=RESULTS/'lincs_gefitinib_dose_forecast.json.gz'


def dose_fraction(dose,reference_dose,fraction):
    require(all(isfinite(x) for x in (dose,reference_dose,fraction)) and dose>=0 and reference_dose>0
            and 0<fraction<1,'Invalid dose or reference fraction')
    return dose/(dose+reference_dose*(1-fraction)/fraction)


def freeze(folder):
    roster=read_json(ROSTER)
    ent=read_json(RESULTS/'flat90_amit_registration.json.gz')['entrez']
    ent['MYC']='4609'
    metadata=folder/'gene_info_2017-03-06.txt.gz'
    with gzip.open(metadata,'rt') as stream:
        genes={r['pr_gene_symbol']:r['pr_gene_id'] for r in csv.DictReader(stream,delimiter='\t')
               if r['pr_is_lm']=='1' and ent.get(r['pr_gene_symbol'])==r['pr_gene_id']}
    require(len(genes)==30 and len(set(genes.values()))==30,'Unexpected directly measured gene identities')
    platefile=folder/'inst_info_2017-03-06.txt.gz'
    plates=defaultdict(lambda:dict(drug={},DMSO=[]))
    with gzip.open(platefile,'rt') as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            name=r['det_plate']
            if r['cell_id']!='MCF10A' or not name.startswith('LJP006_MCF10A_') or r['pert_iname'] not in ('DMSO','gefitinib'):
                continue
            require(name==r['inst_id'].split(':')[0],'Well and plate disagree')
            p=plates[name]
            p['hours']=int(float(r['pert_time']))
            if r['pert_iname']=='gefitinib':
                dose=float(r['pert_dose'])
                require(r['pert_dose_unit']=='µM' or r['pert_dose_unit'] in ('uM','um'),'Unrecognized drug units')
                require(dose not in p['drug'],'Repeated dose on the same plate')
                p['drug'][dose]=r['inst_id']
            else:
                p['DMSO'].append(r['inst_id'])
    require(len(plates)==6 and sorted(r['hours'] for r in plates.values())==[3]*3+[24]*3 and
            all(tuple(sorted(p['drug']))==DOSES and 24<=len(p['DMSO'])<=26 for p in plates.values()),
            'Unexpected LJP006 dose, time or control roster')
    path=RESULTS/'egfr_cell_mixture_response.json.gz'
    prior=read_json(path)['records']['0.0004']
    f=prior['complete_block_fraction']
    full_path=RESULTS/'egfr_receptor_activity_grid.json.gz'
    full=read_json(full_path)
    pred={}
    for hour in (3,24):
        idx=full['minutes'].index(hour*60)
        pred[hour]={}
        for dose in DOSES:
            frac=dose_fraction(dose,.5,f)
            curves={}
            for g in genes:
                u,c,p=[full['models'][r]['rna_log2'][g][idx] for r in ['1','0','0.1']]
                curves[g]=dict(dose_mixture=mixed_log2(u,c,frac)-u,fixed_mixture=mixed_log2(u,c,f)-u,
                               homogeneous=p-u,constant=0.)
            pred[hour][dose]=dict(fraction=frac,log2_vs_untreated=curves)
    return dict(native_genes=sorted(genes.keys()-{'MYC'}),persistent=sorted(set(roster['repeat_misses'])&genes.keys()),
                gene_to_entrez=genes,plates=dict(plates),hours=[3,24],doses_uM=DOSES,forecasts=pred,
                reference_fraction=f,half_fraction_uM=.5*(1-f)/f,source_sha256={p.name:sha(p)
                for p in (path,full_path,metadata,platefile,PLAN,Path(__file__),ROSTER,RESULTS/'flat90_amit_registration.json.gz')})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('metadata',type=Path)
    save(FREEZE,freeze(cli.parse_args().metadata))
