"""Enroll two independent selective PI3K inhibitor cohorts using physical source metadata only."""
import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
import re

from extract_lincs_level3_wells import NAME
from score_flat90_transfer import RESULTS,read_json,require,save,sha

CODES={'BRD-K54997624':('BYL719','alpelisib','LJP005'),'BRD-K42191735':('buparlisib','buparlisib','LJP005'),
       'BRD-K52911425':('GDC-0941','GDC-0941','LJP006')}


def broad(directory):
    head=directory/(NAME+'.metadata.gz')
    inst=directory/'GSE70138_Broad_LINCS_inst_info_2017-03-06.txt.gz'
    geneinfo=directory/'GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz'
    with gzip.open(head,'rt') as stream:
        rows=list(csv.reader(stream,delimiter='\t'))
    require(rows[1]==['22268','78980','12','11'] and len(rows)==14,'Wrong physical Level 3 header')
    meta={r[0].strip():r[13:] for r in rows[2:]}
    with gzip.open(inst,'rt') as stream:
        reference={(r['det_plate'],r['det_well']):r for r in csv.DictReader(stream,delimiter='\t') if r['cell_id']=='MCF10A'}
    with gzip.open(geneinfo,'rt') as stream:
        landmarks={r['pr_gene_symbol']:r['pr_gene_id'] for r in csv.DictReader(stream,delimiter='\t') if r['pr_is_lm']=='1'}
    roster=read_json(RESULTS/'lincs_mek_kinase_forecast_tight.json.gz')
    require(len(roster['gene_to_entrez'])==30 and all(landmarks[g]==str(n) for g,n in roster['gene_to_entrez'].items()),
            'Direct landmark coverage differs')
    wells={};cols={};missing=[]
    for i,p in enumerate(meta['det_plate']):
        block=p.split('_')[0];code=meta['SM_LINCS_ID'][i]
        if not p.startswith(('LJP005_MCF10A_','LJP006_MCF10A_')) or (code!='DMSO' and (code not in CODES or block!=CODES[code][2])):
            continue
        original,official,_=('DMSO','DMSO',block) if code=='DMSO' else CODES[code]
        key=p,meta['det_well'][i]
        name=':'.join(key)
        require(meta['SM_Name'][i]==original and meta['CL_Name'][i]=='MCF10A','Unexpected original well')
        if key not in reference:
            missing.append([name,official])
            continue
        assigned=reference[key];h=int(meta['SM_Time'][i]);d=0. if code=='DMSO' else float(meta['SM_Dose'][i])
        require(assigned['pert_id']==code and assigned['pert_iname']==official and h==float(assigned['pert_time']) and h in (3,24)
                and name not in cols and (code=='DMSO' or (meta['SM_Dose_Unit'][i]=='um' and assigned['pert_dose_unit']=='um' and
                abs(float(assigned['pert_dose'])-d)<.011)),'Conflicting cross-release well assignment')
        wells[name]=[p,h,official,d];cols[name]=i
    require(Counter(w[2] for w in wells.values())=={'alpelisib':36,'buparlisib':34,'GDC-0941':34,'DMSO':295},'Wrong physical cohort')
    return dict(columns=cols,wells=wells,unmatched=missing,gene_to_entrez=roster['gene_to_entrez'],panels=dict(
        native=roster['native_genes'],historical_misses=roster['persistent'],MYC=['MYC']),
        source_sha256={p.name:sha(p) for p in (head,inst,geneinfo)})


def msk(directory):
    meta=directory/'GSE157858.soft';samples=read_json(directory/'GSE157858-samples.json')
    entities={r.splitlines()[0]:r for r in re.split(r'\^SAMPLE = ',meta.read_text())[1:]}
    require([(x['gsm'],x['condition'],x['replicate']) for x in samples]==
            [(f'GSM477692{i}',arm,rep) for i,arm,rep in [(6,'DMSO',1),(7,'DMSO',2),(8,'DMSO',3),(9,'BYL719',1)]]+
            [('GSM4776930','BYL719',2),('GSM4776931','BYL719',3)],'Wrong parental series')
    for sample in samples:
        text=entities[sample['gsm']]
        expected=f"MCF10A Parental R{sample['replicate']} {sample['condition']} 4 hours"
        require('!Sample_source_name_ch1 = '+expected+'\n' in text and '!Sample_organism_ch1 = Homo sapiens\n' in text and
                '!Sample_characteristics_ch1 = genotype: wildtype\n' in text,'Incorrect original specimen')
        filename=sample['url'].rsplit('/',1)[1];path=directory/filename
        with gzip.open(path,'rt') as source:
            require(source.readline().split()==['Name','Length','EffectiveLength','TPM','NumReads'],'Unexpected transcript quantity header')
        sample['file']=filename;sample['sha256']=sha(path)
    prior=read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    ids={**prior['target_ids'],'MYC':'ENSG00000136997','DUSP6':'ENSG00000139318'}
    require(len(ids)==91 and len(set(ids.values()))==91,'Unclear enrolled human gene identity')
    return dict(samples=samples,stable=ids,panels=dict(native=sorted(prior['target_ids']),historical_misses=prior['repeat_misses'],
                MYC=['MYC'],DUSP6=['DUSP6'],FOXO_targets=['MDM2','CTNNB1']),design_sha256=sha(meta))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cohort',choices=['Broad','MSK']);cli.add_argument('directory',type=Path)
    args=cli.parse_args()
    save(RESULTS/f'alpelisib_{args.cohort.lower()}_design.json.gz',{'Broad':broad,'MSK':msk}[args.cohort](args.directory))
