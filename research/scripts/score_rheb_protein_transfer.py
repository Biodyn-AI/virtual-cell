"""Compare total human RHEB and its mature RNA with separate growth-factor measurements."""
import argparse
import csv
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import mean,median

from audit_rheb_rsk3_observations import robust_interval
from score_flat90_transfer import RESULTS,read_json,require,save,sha

HOURS=[1,4,8,24]
SEAL=RESULTS/'rheb_gross_total_protein_forecast.json.gz'


def predict():
    from fit_erk_rna_response import solve
    from fit_rheb_rsk3_response import build,path
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    fitted=read_json(path('RHEB','fit'))
    output={}
    for arm,gain in [('native',None),('revised',fitted['selected_gain'])]:
        xml,_,_,_=build('RHEB',gain)
        rhs=ConcentrationRHS(xml,{g:0. for g in LIGANDS})
        # Each native cytoplasmic protein state contains one RHEB molecule.
        species=[s for s in rhs.species if 'rheb' in s.lower() and not s.startswith(('ig_','ag_','m_'))]
        require(set(species)=={'RhebD','RhebT','RhebT_TSC'},'Unexpected RHEB-bearing species')
        indices=[rhs.species.index(s) for s in species]
        contrasts={}
        for grade,tol in [('tight',1e-9),('standard',1e-8)]:
            start=solve(rhs,rhs.initial_state,[0,1080],tol).y[:,-1]
            measurements={}
            for dose in (0.,1.56):
                state=solve(rhs,add_ligand_bolus(rhs.species,start,'E',dose),[0,*[h*60 for h in HOURS]],tol).y
                measurements[dose]=state[indices].sum(axis=0)
            contrasts[grade]=[log2(a/b) for a,b in zip(measurements[1.56][1:],measurements[0.][1:])]
        require(max(abs(a-b) for a,b in zip(contrasts['tight'],contrasts['standard']))<1e-5,'RHEB protein solver disagreement')
        output[arm]=dict(model_sha256=sha256(xml.encode()).hexdigest(),states=species,forecast=contrasts)
    return dict(hours=HOURS,primary_h=24,dose_nM=1.56,preparation_h=18,reference='paired PBS',arms=output,
                total_protein_reagent='Rheb-M-C',fit_sha256=sha(path('RHEB','fit')))


def score(directory,frozen):
    import pandas as pd
    require(sha(SEAL)==frozen,'Protein forecasts differ')
    run=read_json(SEAL);metadata=read_json(RESULTS/'myc_assay_contexts.json')
    annotation=directory/'annotation.csv';matrix=directory/'gross_7.xlsx'
    require(sha(annotation)==metadata['sha256'][annotation.name] and sha(matrix)==metadata['sha256'][matrix.name],'Primary Gross source differs')
    with annotation.open() as stream:
        row,=[r for r in csv.DictReader(stream) if r['Symbols']=='RHEB' and r['Sites']=='NA']
    require(row['MDD']=='Rheb-M-C','Unregistered protein reagent')
    cells=pd.read_excel(matrix,sheet_name='MDD_RPPA_Level3').set_index('antibody')
    antibody=row['MDD_style']
    require(antibody=='Rheb' and cells.index.is_unique and antibody in cells.index,'Missing unique total RHEB antibody')
    records={}
    for i,h in enumerate(HOURS):
        names={(s['replicate'],s['arm']):key for key,s in metadata['gross_RPPA']['samples'].items() if s['hour']==h}
        effects=[float(cells.at[antibody,names[b,'EGF']]-cells.at[antibody,names[b,'PBS']]) for b in 'ABC']
        forecast={k:v['forecast']['tight'][i] for k,v in run['arms'].items()};forecast['constant']=0.
        records[h]=dict(batch_log2=effects,median_log2=median(effects),forecast=forecast,
            errors={k:abs(v-median(effects)) for k,v in forecast.items()},robust_range=robust_interval(effects))
    return dict(forecast_sha256=frozen,assays_sha256={p.name:sha(p) for p in (annotation,matrix)},hours=records,
                mae={arm:mean(row['errors'][arm] for row in records.values()) for arm in ('native','revised','constant')})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['freeze','score']);cli.add_argument('--source',type=Path);cli.add_argument('--sha')
    args=cli.parse_args()
    if args.action=='freeze':
        save(SEAL,predict())
    else:
        save(RESULTS/'rheb_gross_total_protein_score.json.gz',score(args.source,args.sha))
