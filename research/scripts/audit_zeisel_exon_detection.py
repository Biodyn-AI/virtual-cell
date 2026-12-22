"""Read back vendor background-detection scores for the sixteen exon-array targets."""
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean,median

from review_carrera_rna import RESULTS, document
from score_zeisel_sixteen_specificity import WINDOWS, aligned_forecasts
from zeisel_precursor import matrix_signals


def detected_curves(signals,probabilities,cutoffs,minutes):
    if len(cutoffs)!=3*len(minutes):
        raise ValueError('Unexpected destructive-sampling design')
    available=[]
    values={}
    for probe,series in signals.items():
        probabilities_by_sample=probabilities[probe]
        if len(series)!=len(cutoffs) or len(probabilities_by_sample)!=len(cutoffs):
            raise ValueError('Missing probe outcomes')
        rows=[]
        for i in range(0,len(series),3):
            level=mean(series[i:i+3])
            detected=all(c is not None and p<=c for p,c in zip(probabilities_by_sample[i:i+3],cutoffs[i:i+3]))
            rows.append(level if detected and level>8 else None)
        values[probe]=rows
    for i in range(len(minutes)):
        available.append(sorted(p for p,rows in values.items() if rows[0] is not None and rows[i] is not None))
    fixed=sorted(set.intersection(*(set(row) for row in available)))
    def summarize(groups):
        return [median(math.log2(values[p][i]/values[p][0]) for p in probes) if probes else None
                for i,probes in enumerate(groups)]
    return dict(sets_by_minute=available,endpoint_log2=summarize(available),fixed_sets=fixed,
                fixed_log2=summarize([fixed]*len(minutes)))


def read_probabilities(path,sample,expected_hash,probes):
    desired={p.encode() for p in probes}
    digest=sha256()
    rows={}
    header=None
    with gzip.open(path,'rb') as table:
        for line in table:
            digest.update(line)
            if line.startswith(b'#'):
                continue
            key,_,field=line.rstrip().partition(b'\t')
            if header is None:
                header=(key,field.decode())
            elif key in desired:
                value=float(field)
                if not 0<=value<=1 or key.decode() in rows:
                    raise ValueError('Duplicate or invalid vendor probability')
                rows[key.decode()]=value
    if digest.hexdigest()!=expected_hash or header!=(b'probeset_id',sample+'.CEL') or set(rows)!=set(probes):
        raise ValueError('Incomplete or mismatched native DABG table for '+sample)
    return rows


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    cli.add_argument('matrix',type=Path)
    args=cli.parse_args()
    vendor_path=RESULTS/'zeisel_dabg_development.json.gz'
    vendor=document(vendor_path)
    rules={strand:document(RESULTS/name) for strand,name in [
        ('both','zeisel_sixteen_specificity_score.json.gz'),('sense','zeisel_sixteen_sense_target_score.json.gz')]}
    minutes=vendor['minutes']
    samples=vendor['samples']
    if samples!=[f'GSM{i}' for i in range(601318,601339)] or minutes!=[0,20,40,60,120,240,480]:
        raise ValueError('Incorrect vendor samples or clocks')
    probes=rules['both']['probe_sets'].keys()
    body=args.matrix.read_bytes()
    if sha256(body).hexdigest()!=rules['both']['source_matrix_sha256']:
        raise ValueError('Original array matrix differs')
    signals=matrix_signals(body,'GSE24391',set(probes))
    tables=[read_probabilities(args.work/'native-tables'/(s+'.summary.txt.gz'),s,vendor['source_qc'][s]['vendor_table_sha256'],probes)
            for s in samples]
    pvals={p:[table[p] for table in tables] for p in probes}
    genes=rules['both']['groups']
    arms,forecast_hashes=aligned_forecasts(genes,minutes)
    output=dict(study='GSE24391',minutes=minutes,samples=samples,source_vendor_report_sha256=sha256(vendor_path.read_bytes()).hexdigest(),
                matrix_sha256=sha256(body).hexdigest(),forecast_files_sha256=forecast_hashes,probabilities=pvals,analyses={})
    for fdr,source in vendor['variants'].items():
        cutoffs=source['bh_5pct_by_sample']
        if cutoffs!=[vendor['source_qc'][s]['bh_5pct'][fdr] for s in samples]:
            raise ValueError('Background cutoffs differ from their sample records')
        output['analyses'][fdr]={}
        for strand,registered in rules.items():
            strand_results={}
            output['analyses'][fdr][strand]=strand_results
            for rule in ('registered','exact_specific','one_substitution_specific'):
                observations={}
                for gene in genes:
                    sets=registered['genes'][gene]['profiles'][rule]['available_sets']
                    observations[gene]=detected_curves({p:signals[p] for p in sets},pvals,cutoffs,minutes)
                summaries={}
                for stock in ('fixed_log2','endpoint_log2'):
                    summaries[stock]={}
                    for window,indices in WINDOWS.items():
                        paired=[g for g in genes if all(observations[g][stock][i] is not None for i in indices)]
                        statistics={}
                        for arm,forecasts in arms.items():
                            errors={g:mean(abs(forecasts[g][i]-observations[g][stock][i]) for i in indices) for g in paired}
                            statistics[arm]=dict(per_gene_mae=errors,mean_gene_mae=mean(errors.values()) if errors else None)
                        summaries[stock][window]=dict(genes=paired,arms=statistics)
                strand_results[rule]=dict(genes=observations,summary=summaries)
    dest=RESULTS/'zeisel_sixteen_exon_dabg.json.gz'
    payload=gzip.compress(json.dumps(output,sort_keys=True,allow_nan=False).encode(),mtime=0)
    if dest.exists() and dest.read_bytes()!=payload:
        raise ValueError('A different detection audit already exists')
    dest.write_bytes(payload)


if __name__=='__main__':
    main()
