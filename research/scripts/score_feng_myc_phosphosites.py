"""Read the registered parental MYC degron and ERK activation-loop contrasts."""
import argparse
import ast
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from score_feng_protein import ROOT,SOURCE,channel_map,protein_sequences,unique_backbone

ASSIGNMENTS={('P01106','T58tS62s'):'MYC_T58_S62',('P01106','S62s'):'MYC_S62',
             ('P28482','T185tY187y'):'MAPK1_T185_Y187',('P27361','T202tY204y'):'MAPK3_T202_Y204'}
INHIBITOR_SHA='c4d0ca8a29af20a3d957fce79256fe486278e450e99b3c0fb1575a4eb6fc4634'
ANALYSIS_SHA='1dd5f86047b9c1922129d0e24104b28547df96a93223eda174cf3b88bcbf7e3f'


def verified_sites(peptide,accession,residue,proteins):
    backbone=unique_backbone(peptide,accession,proteins)
    if backbone is None or proteins[accession].count(backbone)!=1:
        raise ValueError('Non-unique phosphopeptide')
    marked=peptide.split('.')[1]
    start=proteins[accession].index(backbone)+1
    sites=[(m[0][0],start+len(marked[:m.start()].replace('*',''))) for m in re.finditer(r'[STY]\*',marked)]
    if ''.join(f'{aa}{i}{aa.lower()}' for aa,i in sites)!=residue:
        raise ValueError('Submitted and sequence-localized phosphosites differ')
    return tuple(aa+str(i) for aa,i in sites)


def drug_contrast(values,drug,replicate):
    with_egf=difference(values[drug+'+EGF_'+replicate],values['DMSO+EGF_'+replicate])
    basal=difference(values[drug+'_'+replicate],values['DMSO_'+replicate])
    return dict(with_EGF=with_egf,without_EGF=basal,interaction=difference(with_egf,basal))


def difference(a,b):
    if a is None or b is None:
        return None
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (a,b)):
        raise ValueError('Invalid phosphopeptide abundance')
    return a-b


def target_rows(path,sheet_index,proteins):
    from openpyxl import load_workbook
    book=load_workbook(path,read_only=True,data_only=True)
    try:
        iterator=book.worksheets[sheet_index].values
        columns={key:i for i,key in enumerate(next(iterator)) if isinstance(key,str)}
        found={}
        for row in iterator:
            accession,residue=(row[columns[key]] for key in ('UniProt','Residue'))
            target=ASSIGNMENTS.get((accession,residue))
            if not target:
                continue
            peptide=row[columns['Peptide']]
            sites=verified_sites(peptide,accession,residue,proteins)
            if target in found:
                raise ValueError('Multiple registered phosphopeptide rows for '+target)
            found[target]=dict(peptide=peptide,sites=sites,ascore=row[columns['AScore']],
                               measurements={k:row[i] for k,i in columns.items() if k.startswith(('MCF10A_','Sample_'))})
    finally:
        book.close()
    return columns,found


def score(feng,extra):
    source={feng/'feng-time.xlsx':SOURCE['time'],feng/'feng-source.fasta':SOURCE['fasta'],
            feng/'feng-analysis.qmd':ANALYSIS_SHA,extra/'feng-inhib-0.xlsx':INHIBITOR_SHA}
    if any(sha256(p.read_bytes()).hexdigest()!=digest for p,digest in source.items()):
        raise ValueError('Changed Feng workbook, code or native sequence')
    proteins=protein_sequences(feng/'feng-source.fasta')
    header,rows=target_rows(feng/'feng-time.xlsx',2,proteins)
    pairs=channel_map(header,'time')
    if set(rows)!=set(ASSIGNMENTS.values()) or any(not 19<=v['ascore']<60 for v in rows.values()):
        raise ValueError('Expected the four registered lower-confidence time series')
    for v in rows.values():
        v['log2_change']={s:difference(v['measurements'][a],v['measurements'][b]) for s,(a,b) in pairs.items()}
    differences={s:difference(rows['MYC_T58_S62']['log2_change'][s],rows['MYC_S62']['log2_change'][s]) for s in pairs}
    directions={}
    for myc in ('MYC_T58_S62','MYC_S62'):
        for erk in ('MAPK1_T185_Y187','MAPK3_T202_Y204'):
            a,b=rows[myc]['log2_change'],rows[erk]['log2_change']
            use=[s for s in pairs if a[s] is not None and b[s] is not None and abs(a[s])>=.05 and abs(b[s])>=.05]
            directions[myc+'_'+erk]=dict(material_both=len(use),same=sum(a[s]*b[s]>0 for s in use),
                                          opposite=sum(a[s]*b[s]<0 for s in use),eligible_pairs=use)
    _,inhibited=target_rows(extra/'feng-inhib-0.xlsx',0,proteins)
    key=ast.literal_eval(re.search(r'mcf_ih_pept_exp2_cols = (\{[^}]+\})',(feng/'feng-analysis.qmd').read_text())[1])
    registered=inhibited['MYC_T58_S62']
    if not 19<=registered['ascore']<60 or inhibited['MYC_S62']['ascore']>=19 or len(key)!=16 or len(set(key.values()))!=16:
        raise ValueError('Unexpected inhibitor localization or sample assignment')
    values={key[s]:v for s,v in registered['measurements'].items()}
    effects={drug:{label:drug_contrast(values,drug,label) for label in ('R1','R2')}
             for drug in ('AZD0530','LY294002','LJH686')}
    return dict(source_sha256={p.name:s for p,s in source.items()},time=rows,
                primary_ascore60_eligible=[],secondary_ascore_min=19,double_minus_single_log2=differences,
                time_directions=directions,inhibitor=dict(eligible_target=registered['peptide'],ascore=registered['ascore'],
                sample_key=key,measurements=values,effects=effects,EGF_alone_log2={r:difference(values['DMSO+EGF_'+r],values['DMSO_'+r])
                for r in ('R1','R2')},single_S62_ascore=inhibited['MYC_S62']['ascore']),
                denominator='phosphopeptide abundance; no quantified total MYC')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('feng',type=Path)
    cli.add_argument('extra',type=Path)
    args=cli.parse_args()
    output=ROOT/'results/feng_myc_phosphosites.json'
    payload=json.dumps(score(args.feng,args.extra),indent=2,sort_keys=True,allow_nan=False)+'\n'
    if output.exists() and output.read_text()!=payload:
        raise ValueError('A different phosphosite analysis is already saved')
    output.write_text(payload)
