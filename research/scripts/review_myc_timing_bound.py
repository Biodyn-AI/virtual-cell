"""Bound the duration of a sustained late MYC RNA increase under constant translation and clearance."""
from itertools import product
from math import isfinite,log,log1p
from pathlib import Path
from statistics import mean

from review_myc_transcript_mixture import PROTEIN
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def maximum_duration(rna_floor,late_protein,half_time):
    require(all(isfinite(x) and x>0 for x in (rna_floor,late_protein,half_time)),'Positive stocks and half-life required')
    # Even starting at zero protein, constant production produces R*(1-exp(-k*t)) relative to a steady PBS arm.
    return -log1p(-late_protein/rna_floor)*half_time/log(2.) if rna_floor>late_protein else None


def evaluate(path):
    quant=read_json(path)
    mapping_path=RESULTS/'myc_v24_peptide_encoding_gross.json.gz'
    peptide_sets=list(read_json(mapping_path)['encoding_transcripts'].values())
    require(all(set(s)==set(peptide_sets[0]) for s in peptide_sets),'Protein peptides require different transcript mixtures')
    chase_path=RESULTS/'myc_control_chase_external_score.json';half=read_json(chase_path)['half_minutes']['protein']
    arms={a:[s['GSM'] for s in quant['group_membership'] if s['group']==a] for a in ('PBS','EGF')}
    require(len(arms['PBS'])==len(arms['EGF'])==3 and set(quant['samples'])==set(arms['PBS']+arms['EGF']),'Different biological members')
    output={}
    for label,ids in [('all_MYC',next(iter(quant['samples'].values()))['MYC_tpm'].keys()),('encoding_all_nine_peptides',peptide_sets[0])]:
        values={sample:sum(row['MYC_tpm'][t] for t in ids) for sample,row in quant['samples'].items()}
        def ratio(pbs,egf):
            return mean(values[w] for w in egf)/mean(values[w] for w in pbs)
        fold=ratio(arms['PBS'],arms['EGF'])
        omitted={p+' / '+e:ratio([w for w in arms['PBS'] if w!=p],[w for w in arms['EGF'] if w!=e]) for p,e in product(arms['PBS'],arms['EGF'])}
        observed=PROTEIN['McLean']
        output[label]=dict(sample_TPM=values,fold=fold,leave_one_per_arm=omitted,protein_to_rna=observed/fold,
                           max_sustained_minutes={str(h):maximum_duration(fold,observed,h) for h in (10.,half,20.)},
                           omission_durations_minutes={k:maximum_duration(f,observed,half) for k,f in omitted.items()})
    return dict(protein_fold=PROTEIN['McLean'],basal_protein_half_minutes=half,observations=output,
                assumptions='Constant clearance, translation proportional to the selected RNA pool, steady vehicle and nonnegative starting treated protein',
                source_sha256={p.name:sha(p) for p in (path,mapping_path,chase_path,Path(__file__))})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('quantification',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();save(args.output,evaluate(args.quantification))
