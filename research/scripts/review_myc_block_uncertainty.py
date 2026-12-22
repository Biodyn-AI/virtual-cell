"""Separate biological omission, sampling-block variability and strandedness in matched MYC RNA observations."""
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from score_dusp6_gse282654 import SAMPLES
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def fold(stocks,arms):
    averages={arm:mean(stocks[w] for w in samples) for arm,samples in arms.items()}
    require(all(isfinite(v) and v>=0 for v in averages.values()),'Nonfinite or negative RNA estimate')
    return averages['EGF']/averages['PBS'] if averages['PBS']>0 else None


def block_contrasts(libraries,arms):
    keys=[f'block{i}' for i in range(1,9)]
    require(set(libraries)==set(arms['EGF']+arms['PBS']) and all(set(r)==set(keys) for r in libraries.values()),
            'Every culture requires eight matched sampling strata')
    def group(selected):
        return fold({w:mean(r[k] for k in selected) for w,r in libraries.items()},arms)
    return dict(per_block_fold=[group([k]) for k in keys],
                leave_one_block_fold=[group([k for k in keys if k!=left]) for left in keys],
                technical_average_fold=group(keys))


def review():
    paths={k:RESULTS/f'myc_mclean_v24_{k}.json.gz' for k in ('pooled','pooled_RF','blocks')}
    sources={k:read_json(p) for k,p in paths.items()}
    encoding=RESULTS/'myc_v24_peptide_encoding_gross.json.gz'
    compatible=list(read_json(encoding)['encoding_transcripts'].values())
    require(all(set(s)==set(compatible[0]) for s in compatible),'The measured peptides require distinct coding sets')
    arms={a:[s['GSM'] for s in SAMPLES if s['group']==a] for a in ('EGF','PBS')}
    keys=set(sources['pooled']['samples'])
    require(all(set(x['samples'])==keys and x['reference']==sources['pooled']['reference'] for x in sources.values()),
            'Pooled and technical estimates must use the same cultures and reference')
    genes=next(iter(sources['pooled']['samples'].values()))['MYC_tpm'].keys()
    groups={'all_MYC':list(genes),'all_peptide_encoding':compatible[0],**{g:[g] for g in genes}}
    output={}
    for label,selected in groups.items():
        def stock(row):
            return sum(row['MYC_tpm'][g] for g in selected)
        contrasts={}
        for method in ('pooled','pooled_RF'):
            entries=sources[method]['samples']
            quantities={w:stock(r) for w,r in entries.items()}
            counts={w:sum(r['MYC_estimated_fragments'][g] for g in selected) for w,r in entries.items()}
            dropped={p+' / '+e:fold(quantities,{'PBS':[w for w in arms['PBS'] if w!=p],'EGF':[w for w in arms['EGF'] if w!=e]})
                     for p,e in product(arms['PBS'],arms['EGF'])}
            contrasts[method]=dict(fold=fold(quantities,arms),sample_tpm=quantities,sample_estimated_fragments=counts,
                                   min_fragments=min(counts.values()),min_TPM=min(quantities.values()),omit_one_per_arm=dropped)
        blocks={w:{k:stock(r) for k,r in per_block.items()} for w,per_block in sources['blocks']['samples'].items()}
        output[label]=dict(coding_transcripts=selected,quantifications=contrasts,technical_blocks=block_contrasts(blocks,arms))
    return dict(arms=arms,estimates=output,source_sha256={p.name:sha(p) for p in [*paths.values(),encoding,Path(__file__)]},
                interpretation='Biological omissions resample cultures; matched read blocks examine technical dispersion in the same six libraries')


if __name__=='__main__':
    save(RESULTS/'myc_mclean_v24_block_uncertainty.json.gz',review())
