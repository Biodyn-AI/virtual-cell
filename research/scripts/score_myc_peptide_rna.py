"""Compare RNAs encoding each observed human MYC peptide with its measured response."""
import argparse
from itertools import groupby,product
from pathlib import Path
from statistics import mean
from urllib.parse import urlsplit
import gzip

from quantify_myc_sra_subsamples import held_transcripts
from review_myc_transcript_mixture import PROTEIN,V24_SHA,gross_sources,ratios
from score_dusp6_gse282654 import SAMPLES
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_myc_late_rna import MYC,REFS

PEPTIDES=RESULTS/'myc_measured_proteoform_regions.json.gz'
GROSS=RESULTS/'myc_late_rna_evaluation.json'


def peptide_observer(encoding,tpms,counts,arms,protein_fold,cutoff):
    wells=arms['PBS']+arms['EGF']
    require(len(set(wells))==len(wells) and min(map(len,arms.values()))>=2,'Ambiguous culture membership')
    supported=sorted(t for t in encoding if all(tpms[w][t]>=1. and counts[w][t]>=cutoff for w in wells))
    def compare(pbs,egf):
        stocks={t:{a:mean(tpms[w][t] for w in group) for a,group in [('PBS',pbs),('EGF',egf)]} for t in supported}
        return ratios(stocks,protein_fold)
    # Pool compatible transcripts to test equal initiation when short reads cannot distinguish isoforms.
    means={a:mean(sum(tpms[w][t] for t in encoding) for w in group) for a,group in arms.items()}
    return dict(eligible=supported,fixed_transcript_weights=compare(arms['PBS'],arms['EGF']),
                proportional_to_all_encoding_rna=means['EGF']/means['PBS'] if means['PBS'] else None,
                omit_one_per_arm={p+' / '+e:compare([w for w in arms['PBS'] if w!=p],[w for w in arms['EGF'] if w!=e])
                                  for p,e in product(arms['PBS'],arms['EGF'])})


def coding_sequences(path):
    require(sha(path)==V24_SHA,'Original GENCODE v24 translation checksum changed')
    sequences={}
    with gzip.open(path,'rt') as fasta:
        for header,rows in groupby(fasta,lambda r:r.startswith('>')):
            if header:
                fields=next(rows).rstrip().split('|')
            elif fields[1] in REFS:
                sequence=''.join(r.strip() for r in rows)
                require(fields[2]==MYC and fields[1] not in sequences and len(sequence)==int(fields[7]),'Invalid MYC translation')
                sequences[fields[1]]=sequence
    require(set(sequences)==set(REFS),'Missing coding transcript')
    return sequences


def gross_libraries(folder):
    samples={};sources={}
    for number,record in read_json(GROSS)['samples'].items():
        if record['hour']!=24:
            continue
        path=folder/Path(urlsplit(record['url']).path).name
        digest=sha(path)
        require(digest==record['sha256'],'Original Gross RNA library changed')
        with gzip.open(path,'rt') as stream:
            quant=held_transcripts(stream,set(REFS),MYC)
        require(quant['MYC_tpm']==record['transcript_TPM'],'Deposited transcript estimates differ')
        samples['GSM'+number]=quant;sources['GSM'+number]=digest
    return samples,sources


def assess(paths,translation,gross_folder):
    peptides=read_json(PEPTIDES)['peptides']
    sequences=coding_sequences(translation)
    mapping={p:sorted(t for t,s in sequences.items() if p in s) for p in peptides}
    require(all(mapping.values()),'Observed peptide missing from all registered v24 human products')
    gross,identities=gross_libraries(gross_folder)
    _,gross_arms=gross_sources()
    arms={arm:[s['GSM'] for s in SAMPLES if s['group']==arm] for arm in ('PBS','EGF')}
    studies=[('Gross_'+label,gross,groups) for label,groups in gross_arms.items()]
    for path in paths:
        samples=read_json(path)['samples']
        require(set(samples)==set(arms['PBS']+arms['EGF']) and all(r['GSM']==w for w,r in samples.items()),'Missing matched physical library')
        studies.append((path.stem.split('.')[0],samples,arms))
    summaries={}
    for label,samples,groups in studies:
        tpms={w:r['MYC_tpm'] for w,r in samples.items()};counts={w:r['MYC_estimated_fragments'] for w,r in samples.items()}
        # Gross's immunogen is unspecified. Both scenarios are sensitivity checks, not assignments of specificity.
        observed={p:(ids,peptides[p]['ratios']['egf_24h']) for p,ids in mapping.items()} if not label.startswith('Gross') else {
            'all_reference_products':(list(sequences),PROTEIN['Gross']),
            'without_60aa_product':([t for t,s in sequences.items() if len(s)!=60],PROTEIN['Gross'])}
        summaries[label]={str(c):{p:dict(measured_fold=fold,**peptide_observer(ids,tpms,counts,groups,fold,c))
                                  for p,(ids,fold) in observed.items()} for c in (0,20)}
    return dict(cohorts=summaries,encoding_transcripts=mapping,chain_lengths={t:len(s) for t,s in sequences.items()},
                source_sha256={p.name:sha(p) for p in [PEPTIDES,GROSS,translation,*paths]},gross_original_sha256=identities,
                reviewer_sha256=sha(Path(__file__)),units='24-hour EGF / matched PBS, arithmetic mean per arm')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('translation',type=Path);parser.add_argument('gross_folder',type=Path)
    parser.add_argument('--quant',type=Path,nargs='*',default=[]);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    save(args.output,assess(args.quant,args.translation,args.gross_folder))
