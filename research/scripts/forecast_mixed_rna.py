"""Freeze the fixed mixed transcription law on early exon arrays and assess prior cohorts."""
import argparse
import gzip
import json

from fit_erk_rna_response import ROOT, SERIES, background, forecast
from vhcell.mixed_rna_promoters import mixed_rna_sbml


def main():
    protocols={**SERIES,'GSE24391':(48,3.12,[0,20,40,60,120,240,480]),
               'GSE53405':(18,1.56,[0,20,40,60,120,240])}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('series',choices=protocols)
    args=parser.parse_args()
    gains=json.loads((ROOT/'results/erk_broad_rna_fit.json').read_bytes())['gains']
    p=json.loads((ROOT/'results/broad_rna_promoter_fit.json').read_bytes())['parameters']
    variant=mixed_rna_sbml(background(),gains,p['foxo_odds'],p['inducible_fraction'])
    result=forecast(variant,sorted(gains),args.series,protocol=protocols[args.series])
    result['models']['mixed_promoters']=result['models'].pop('erk_gene_gain')
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    with (ROOT/'results'/f'mixed_broad_{args.series.lower()}.json.gz').open('xb') as f:
        f.write(gzip.compress(body,mtime=0))


if __name__=='__main__':
    main()
