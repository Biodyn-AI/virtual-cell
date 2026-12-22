"""Compare gene-identified basal FZR1 and CDH1 shares of the assayed RNA pools."""
import argparse
import gzip
from math import fsum,isfinite
from pathlib import Path

from review_carrera_rna import RUNS,TITLES,document,load_matrix
from score_flat90_transfer import RESULTS,save,sha

TARGET={'CDH1':'ENSG00000039068','FZR1':'ENSG00000105325'}


def pool_shares(values,total):
    if (set(values)!=set(TARGET) or not isfinite(total) or any(not isfinite(v) or v<=0 for v in values.values())
        or sum(values.values())>total):
        raise ValueError('Invalid assay-wide abundance or gene identity')
    return dict(per_million={g:v/total*1e6 for g,v in values.items()},cdh1_over_fzr1=values['CDH1']/values['FZR1'])


def kiselev(path):
    expected=document(RESULTS/'gse69822_dusp6_score.json')['assays']['rpkm']['compressed_sha256']
    if sha(path)!=expected:
        raise ValueError('Unexpected Kiselev RPKM source')
    basal={}
    selected={}
    with gzip.open(path,'rt') as stream:
        if stream.readline().strip()!='id hgnc_symbol Condition time RPKM SD':
            raise ValueError('Kiselev identities or columns changed')
        for line in stream:
            prefix,condition,t,average,variation=line.rsplit(None,4)
            if (condition,t)!=('WT','0'):
                continue
            identity,*symbols=prefix.split()
            if identity in basal:
                raise ValueError('Repeated Kiselev WT baseline gene')
            basal[identity]=float(average)
            for g,ens in TARGET.items():
                if identity==ens:
                    if symbols!=[g]:
                        raise ValueError('Kiselev target ID and name disagree')
                    selected[g]=dict(average_rpkm=float(average),reported_sd=float(variation))
    if not all(isfinite(v) and v>=0 for v in basal.values()):
        raise ValueError('Incomplete assay-wide RPKM denominator')
    total=fsum(basal.values())
    proportions=pool_shares({g:r['average_rpkm'] for g,r in selected.items()},total)
    return dict(genes_in_denominator=len(basal),total_published_average_rpkm=total,targets=selected,
                **proportions,conditional_whole_cell_at_400000_total={g:v*.4 for g,v in proportions['per_million'].items()},
                source_sha256=expected)


def carrera(folder):
    meta=document(folder/'gene-matrix-manifest.json')
    path=folder/'transcript_summed_TPM.tsv.gz'
    if meta['accessions']!=RUNS or meta['titles']!=TITLES or sha(path)!=meta['table_sha256'][path.name]:
        raise ValueError('Changed cohort or TPM source')
    ids,tpm=load_matrix(path)
    if len(ids)!=meta['genes']:
        raise ValueError('Incomplete assayed RNA pool')
    totals=tpm.sum(axis=0)
    baselines={}
    for i in (0,1,8):
        values={g:float(tpm[ids.index(ens),i]) for g,ens in TARGET.items()}
        baselines[TITLES[i]]=dict(run=RUNS[i],total_tpm=float(totals[i]),**pool_shares(values,float(totals[i])))
    return dict(genes_in_denominator=len(ids),assay_fraction='Exonic poly(A) RNA. Whole-cell versus nuclear preparation is uncertain.',
                baselines=baselines,source_sha256=sha(path))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--carrera',action='store_true')
    args=p.parse_args()
    if args.carrera:
        save(RESULTS/'fzr1_carrera_basal_pool.json',carrera(args.source))
    else:
        save(RESULTS/'fzr1_kiselev_basal_pool.json',kiselev(args.source))
