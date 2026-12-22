"""Seal the live CDK4/6 RNA forecasts together with independent physical well identities."""
import argparse
import csv
import gzip
from pathlib import Path

from fit_palbo_rna_synthesis import FIT,PLAN
from freeze_lincs_drug_dose import FREEZE,DOSES
from score_flat90_transfer import RESULTS,read_json,require,save,sha

OUTPUT=RESULTS/'palbociclib_lincs_external_freeze.json.gz'


def registered_plates(rows,original,doses):
    plates={p:dict(hours=r['hours'],DMSO=[],drug={}) for p,r in original.items()}
    for r in rows:
        p=plates.get(r['det_plate'])
        if p is None or r['pert_iname'] not in ('DMSO','palbociclib'):
            continue
        require(r['cell_id']=='MCF10A' and float(r['pert_time'])==p['hours'] and r['pert_time_unit']=='h','Cell or clock discrepancy')
        if r['pert_iname']=='DMSO':
            p['DMSO'].append(r['inst_id'])
        else:
            d=str(float(r['pert_dose']))
            require(r['pert_id']=='BRD-K51313569' and r['pert_type']=='trt_cp' and r['pert_dose_unit']=='um' and
                    d not in p['drug'],'Wrong chemical, unit or duplicate dose')
            p['drug'][d]=r['inst_id']
    ids=[]
    for name,p in plates.items():
        require(sorted(p['DMSO'])==sorted(original[name]['DMSO']) and set(p['drug'])=={str(d) for d in doses},'Incomplete well assignments')
        ids.extend([*p['DMSO'],*p['drug'].values()])
    require(len(ids)==len(set(ids)),'Repeated physical well')
    return plates


def freeze(metadata):
    require(sha(FREEZE)=='4361a40815ba86bba1e6cc740c8ffa794ef6f8c072e5c89361363ef31391d747','Landmark roster changed')
    previous=read_json(FREEZE)
    require(sha(metadata)==previous['source_sha256'][metadata.name],'Official plate release changed')
    with gzip.open(metadata,'rt') as stream:
        plates=registered_plates(csv.DictReader(stream,delimiter='\t'),previous['plates'],DOSES)
    sources=[metadata,FREEZE,FIT,PLAN,Path(__file__)]
    arms={};numerics={}
    for name in ('shrunk','native','full'):
        paths=[RESULTS/('palbociclib_dose_'+name+tag+'.json.gz') for tag in ('','_tight')]
        sources+=paths
        a,b=map(read_json,paths)
        require(a['sbml_sha256']==b['sbml_sha256'] and a['input_sha256']==sha(FIT) and a['minutes']==b['minutes']==[0,180,1440],
                'Different cell models, training data or clocks')
        delta=max(abs(v-w) for dose,rows in a['live_log2'].items() for g,curve in rows.items() for v,w in zip(curve,b['live_log2'][dose][g],strict=True))
        require(delta<1e-5 and all(max(map(abs,v))==0 for v in b['live_log2']['0.0'].values()),'Solver or vehicle failed')
        numerics[name]=dict(max_difference=delta,sbml_sha256=b['sbml_sha256'])
        arms[name]=b['live_log2']
        if name!='native':
            arms['closed_'+name]=b['closed_form_log2']
    curves={str(h):{str(d):{g:{'constant':0.,**{name:v[str(d)][g][idx] for name,v in arms.items()}}
                  for g in previous['gene_to_entrez']} for d in DOSES} for idx,h in [(1,3),(2,24)]}
    return dict(compound='palbociclib',brd_id='BRD-K51313569',plates=plates,gene_to_entrez=previous['gene_to_entrez'],
                native_genes=previous['native_genes'],persistent=previous['persistent'],hours=[3,24],doses_uM=DOSES,
                forecasts=curves,numerics=numerics,source_sha256={p.name:sha(p) for p in sources})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('metadata',type=Path)
    save(OUTPUT,freeze(cli.parse_args().metadata))
