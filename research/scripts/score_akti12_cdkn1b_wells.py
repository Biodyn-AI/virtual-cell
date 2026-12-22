"""Score sustained and pulse CDKN1B forecasts against registered AKT inhibitor VIII wells."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from pathlib import Path
from statistics import mean

from extract_lincs_level3_wells import HEADER,NAME,SIZE,HashedInput,select_rows
from forecast_akti12_cdkn1b import FIT,FIGURE,PLAN,PROJECTION
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_rheb_ljp005 import SOURCE,plate_measurements

DESIGN=RESULTS/'akti12_broad_enrollment.json.gz'
SEAL=RESULTS/'akti12_cdkn1b_forecast_registration.json.gz'
SCORE=RESULTS/'akti12_cdkn1b_held_rna.json.gz'
IDENTITY=RESULTS/'akti12_compound_identity.json.gz'
DOSE_CODE='BRD-K04887706'
CHEMICAL='BIWGYFZAEWGBAL-UHFFFAOYSA-N'


def reconcile_hydrogen_placement(directory):
    structures=directory/'PubChem-inhibitor-structures.json'
    named=directory/'PubChem-named.json';cas=directory/'PubChem-cas.json';direct=directory/'PubChem-structure.json'
    named_id=read_json(named)['PropertyTable']['Properties'][0]
    require(named_id==read_json(cas)['PropertyTable']['Properties'][0] and named_id['CID']==135398501
            and read_json(direct)['PropertyTable']['Properties'][0]['InChIKey']==CHEMICAL,'Changed name or structure lookup')
    records={r['CID']:r for r in read_json(structures)['PropertyTable']['Properties']}
    require(set(records)=={10196499,135398501},'Unrecognized PubChem identity')
    broad,named_form=[records[k]['InChI'].split('/h') for k in (10196499,135398501)]
    require(len(broad)==len(named_form)==2 and broad[0]==named_form[0] and broad[1]!=named_form[1] and
            records[10196499]['MolecularFormula']==records[135398501]['MolecularFormula']=='C34H29N7O',
            'Different heavy-atom connectivity or unexpected stereochemical layer')
    return dict(formula='C34H29N7O',heavy_atom_connectivity=broad[0],hydrogen_layer_by_cid={'10196499':broad[1],'135398501':named_form[1]},
                Broad_key=CHEMICAL,name_and_CAS_key=named_id['InChIKey'],source_sha256={p.name:sha(p) for p in (structures,named,cas,direct)})


def register(directory,structure):
    official=read_json(structure)['PropertyTable']['Properties']
    require(len(official)==1 and official[0]['InChIKey']==CHEMICAL and official[0]['CID']==10196499,
            'Different reference compound structure')
    pert=directory/'GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz'
    with gzip.open(pert,'rt') as stream:
        reagent,=[r for r in csv.DictReader(stream,delimiter='\t') if r['pert_id']==DOSE_CODE]
    require(reagent['inchi_key']==CHEMICAL and reagent['pert_iname']=='AKT-inhibitor-1-2','Different Broad compound')
    header=directory/(NAME+'.metadata.gz')
    with gzip.open(header,'rt') as stream:rows=list(csv.reader(stream,delimiter='\t'))
    require(rows[1]==['22268','78980','12','11'] and len(rows)==14,'Different well array')
    geo={r[0].strip():r[13:] for r in rows[2:]}
    info=directory/'GSE70138_Broad_LINCS_inst_info_2017-03-06.txt.gz'
    with gzip.open(info,'rt') as stream:
        later={(r['det_plate'],r['det_well']):r for r in csv.DictReader(stream,delimiter='\t') if r['cell_id']=='MCF10A'}
    gene=read_json(RESULTS/'cdkn1b_mk2206_broad_design.json.gz')['landmark']
    require(gene['pr_gene_id']=='1027' and gene['pr_gene_symbol']=='CDKN1B' and gene['pr_is_lm']=='1','Ambiguous reporter')
    wells={};cols={};unmatched=[]
    for i,plate in enumerate(geo['det_plate']):
        code=geo['SM_LINCS_ID'][i]
        if code not in (DOSE_CODE,'DMSO') or not plate.startswith('LJP005_MCF10A_'):
            continue
        key=plate,geo['det_well'][i];name=':'.join(key);drug='DMSO' if code=='DMSO' else 'AKT-inhibitor-1-2'
        require(geo['SM_Name'][i]==drug and geo['CL_Name'][i]=='MCF10A','Unexpected physical label')
        if key not in later:
            unmatched.append([name,drug]);continue
        row=later[key];hour=int(geo['SM_Time'][i]);dose=0. if code=='DMSO' else float(geo['SM_Dose'][i])
        require(row['pert_id']==code and row['pert_iname']==drug and float(row['pert_time'])==hour and name not in wells
                and (code=='DMSO' or (abs(float(row['pert_dose'])-dose)<.011 and row['pert_dose_unit']==geo['SM_Dose_Unit'][i]=='um')),
                'Conflicting drug dose or timing')
        wells[name]=[plate,hour,drug,dose];cols[name]=i
    require(Counter(w[2] for w in wells.values())=={'DMSO':142,'AKT-inhibitor-1-2':32} and
            len(unmatched)==1 and unmatched[0][1]=='DMSO','Unexpected cohort')
    return dict(wells=wells,columns=cols,unmatched=unmatched,reagent=reagent,compound_reference=official[0],
                landmark=gene,inputs={p.name:sha(p) for p in (structure,info,header,pert)},plan_sha256=sha(PLAN))


def registration():
    curves=read_json(PROJECTION)
    require(curves['fit_sha256']==sha(FIT) and curves['plan_sha256']==sha(PLAN) and
            len(curves['arms']['candidate']['primary'])==6,'Incomplete matched candidate')
    return dict(plan_sha256=sha(PLAN),design_sha256=sha(DESIGN),projection_sha256=sha(PROJECTION),
                pharmacodynamics_sha256=sha(FIT),protein_figure_sha256=sha(FIGURE),scorer_sha256=sha(Path(__file__)),
                RNA_source_sha256=SOURCE,compound_identity_sha256=sha(IDENTITY))


def score(directory,structure):
    design=read_json(DESIGN);require(register(directory,structure)==design,'Physical registration changed')
    with (directory/NAME).open('rb') as source:
        raw=HashedInput(source)
        with gzip.GzipFile(fileobj=raw) as stream:
            require(sha256(b''.join(stream.readline() for _ in range(14))).hexdigest()==HEADER,'Different June matrix')
            intensity,records,landmarks=select_rows(stream,22268,78980,{'1027':'CDKN1B'},design['columns'])
        require(raw.size==SIZE and raw.sha256.hexdigest()==SOURCE and landmarks==978,'Incorrect source bytes')
    observed=plate_measurements(design['wells'],intensity['1027'])['AKT-inhibitor-1-2']
    model=read_json(PROJECTION);curves={'constant':{k:0. for k in observed}}
    for state in ('native','candidate','pulse'):
        for activity in model['pulse']:
            prediction={}
            for k in observed:
                hour,dose=k.split(':');i=model['hours'].index(int(hour))
                prediction[k]=(model['pulse'][activity][dose] if state=='pulse' else model['arms'][state][activity][dose]['log2'])[i]
            curves[state+'_'+activity]=prediction
    summaries={}
    for label,keys in [('3h_3.33',['3:3.33']),('24h_3.33',['24:3.33']),('near_source',['3:3.33','24:3.33']),
                       ('10uM',['3:10.0','24:10.0']),('3h',[k for k in observed if k.startswith('3:')]),
                       ('24h',[k for k in observed if k.startswith('24:')]),('all',list(observed))]:
        summaries[label]={arm:dict(mae=mean(abs(source[k]-observed[k]['observed']) for k in keys),
                individual_plate_mae=mean(abs(source[k]-v) for k in keys for v in observed[k]['plates'].values()))
                          for arm,source in curves.items()}
    return dict(registered_sha256=sha(SEAL),source_sha256=SOURCE,physical_source_row=records['1027'],intensities=intensity['1027'],
                plate_contrasts=observed,forecasts=curves,scores=summaries)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('register','identity','seal','score'));cli.add_argument('--directory',type=Path)
    cli.add_argument('--structure',type=Path);cli.add_argument('--digest');args=cli.parse_args()
    if args.action=='identity':save(IDENTITY,reconcile_hydrogen_placement(args.directory))
    elif args.action=='register':save(DESIGN,register(args.directory,args.structure))
    elif args.action=='seal':save(SEAL,registration())
    else:
        require(sha(SEAL)==args.digest and registration()==read_json(SEAL),'Changed experiment registration')
        save(SCORE,score(args.directory,args.structure))
