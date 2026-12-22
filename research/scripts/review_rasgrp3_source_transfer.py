"""Reopen three physical assay archives and verify the conditional sampling results."""
import argparse
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
import tarfile


def read_sampling_check(pairs, ratio):
    # Each observed event in a paired stratum is a Bernoulli trial after conditioning
    # on its total. Multiply one degree-one polynomial per event, independently of
    # the stratified binomial convolution used to produce the interval.
    masses=[1.]
    expected=0.
    for control,treated,control_factor,treated_factor in pairs:
        p=ratio*treated_factor/(control_factor+ratio*treated_factor)
        for _ in range(control+treated):
            masses=[a*(1-p)+b*p for a,b in zip(masses+[0.],[0.]+masses)]
        expected+=(control+treated)*p
    observed=sum(treated for _,treated,_,_ in pairs)
    return sum(masses[observed:]),sum(masses[:observed+1]),expected-observed


def digest(path):
    with path.open('rb') as stream:
        identity=hashlib.sha256()
        for block in iter(lambda:stream.read(1<<20),b''):
            identity.update(block)
    return identity.hexdigest()


def compare(root,medium,hgf,carrera,score_path):
    score=json.load(gzip.open(score_path,'rt'))
    target=score['gene']
    registration=json.loads((root/'chodosh_hgf_rna_enrollment.json').read_text())
    matrix=hgf/'GSE52096_series_matrix.txt.gz'
    assert digest(matrix)==registration['source_sha256'][matrix.name]
    with gzip.open(matrix,'rt') as source:
        for row in csv.reader(source,delimiter='\t'):
            if not row:
                continue
            if row[0]=='ID_REF':
                names=row[1:]
            elif row[0]==registration['entrez'][target]+'_at':
                assert dict(zip(names,map(float,row[1:])))==score['Chodosh']['physical_log2']
                break
        else:
            raise ValueError('Missing Chodosh target')
    counts={}
    with tarfile.open(medium/'GEO-design.tar.gz') as source:
        titles={s['id']:s['title'] for s in json.load(source.extractfile('./samples.json'))}
    archive=medium/'GSE173509_RAW.tar'
    assert digest(archive)==score['GSE173509']['source_sha256'][archive.name]
    with tarfile.open(archive) as source:
        for member in source:
            accession=member.name.split('_')[0]
            with gzip.open(source.extractfile(member),'rt') as stream:
                count,=[int(row[-1]) for row in csv.reader(stream,delimiter='\t') if row[0]==target]
                counts[accession]=count
    historical=json.load(gzip.open(root/'ccne2_medium_release_external_score.json.gz','rt'))
    factors=dict(zip(historical['sample_columns'],historical['factors']['median_ratio']))
    scale={gsm:factors[title.removeprefix('MCF10A ')] for gsm,title in titles.items()}
    for row in score['GSE173509']['specimens']:
        assert (counts[row['id']],scale[row['id']],titles[row['id']])==(row['raw_count'],row['size_factor'],row['title'])
    discrepancies=[]
    for hour,record in score['GSE173509']['contrasts'].items():
        pairs=[]
        for rep,ids in record['replicates'].items():
            a,b=ids['control'],ids['treated']
            assert titles[a]==f'MCF10A replicate{rep}-0h'
            assert titles[b]==f'MCF10A replicate{rep}-{hour}h DMSO'
            pairs.append((counts[a],counts[b],scale[a],scale[b]))
        fit=record['conditional']
        lo,hi=fit['exact_95_ratio']
        low_p=read_sampling_check(pairs,lo)[0]
        high_p=read_sampling_check(pairs,hi)[1]
        score_at_fit=read_sampling_check(pairs,fit['ratio'])[2]
        discrepancies.extend([abs(low_p-.025),abs(high_p-.025),abs(score_at_fit)])
    assert max(discrepancies)<1e-8
    with (carrera/'transcript-genes.tsv').open() as stream:
        transcripts={t for t,g in csv.reader(stream,delimiter='\t') if g==score['stable_id']}
    assert sorted(transcripts)==score['Carrera']['transcript_ids']
    for accession,sample in score['Carrera']['samples'].items():
        path=carrera/'quant'/accession/'abundance.tsv'
        assert digest(path)==sample['quant_sha256']
        with path.open() as stream:
            values=[row for row in csv.DictReader(stream,delimiter='\t') if row['target_id'] in transcripts]
        assert len(values)==len(transcripts)
        for raw,estimate in [('est_counts','estimated_counts'),('tpm','TPM')]:
            assert sum(Decimal(row[raw]) for row in values)==Decimal(sample[estimate])
    for name,identity in score['Carrera']['matrices_sha256'].items():
        assert digest(carrera/name)==identity
    groups=score['independent_finite_clock_summary']['study_clock_counts']
    assert groups=={'GSE173509':6,'Carrera':3}
    for model,mae in score['independent_finite_clock_summary']['mae_log2'].items():
        release=score['GSE173509']
        egf=score['Carrera']
        deviations=[abs(release['forecasts'][model][h]-r['conditional']['log2_ratio']) for h,r in release['contrasts'].items()]
        curve=egf['methods']['primary']['guide_balanced']['log2_fold'][1:]
        deviations.extend(abs(egf['forecasts'][model][str(m)]-v) for m,v in zip((30,90,180),curve))
        assert isclose(sum(deviations)/len(deviations),mae,abs_tol=1e-12)
    return dict(score_sha256=digest(score_path),physical_arrays=len(names),physical_release_files=len(counts),
                carrera_libraries=len(score['Carrera']['samples']),target_transcripts_per_library=len(transcripts),
                six_timepoints_max_absolute_tail_or_score_residual=max(discrepancies),verified_independent_clocks=sum(groups.values()))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for label in ('results','medium','hgf','carrera','score'):
        cli.add_argument(label,type=Path)
    paths=cli.parse_args()
    print(json.dumps(compare(paths.results,paths.medium,paths.hgf,paths.carrera,paths.score),indent=2))
