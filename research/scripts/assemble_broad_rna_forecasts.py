"""Assemble previously frozen model arms into the common prospective study inputs."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('directory',type=Path)
    arg.add_argument('--exon', action='store_true', help='Rebuild the six-arm GSE53405 and GSE24391 inputs')
    args=arg.parse_args()
    results=Path(__file__).resolve().parents[1]/'results'
    protocols = [('GSE6784','gse6784'), ('GSE254479','gse254479'), ('GSE282654','24h_egf')]
    if args.exon:
        protocols = [('GSE53405','gse53405'), ('GSE24391','gse24391')]
    for cohort,suffix in protocols:
        common=(results/f'broad_rna_promoter_forecast_{suffix}.json.gz').read_bytes()
        arm_path = (f'mixed_broad_{suffix}.json.gz' if args.exon else f'erk_broad_{cohort.lower()}.json')
        effective=(results/arm_path).read_bytes()
        old=json.loads(gzip.decompress(common))
        new=json.loads(gzip.decompress(effective) if args.exon else effective)
        if old['rna_minutes']!=new['rna_minutes'] or old['models'].keys()&new['models'].keys():
            raise ValueError('Overlapping model identities or mismatched schedules')
        new['models']={**old['models'],**new['models']}
        genes=set(new['models']['selected'])
        if len(genes)!=20 or any(set(v)!=genes for v in new['models'].values()):
            raise ValueError('Unmatched model panels')
        new['input_sha256']=[sha256(common).hexdigest(),sha256(effective).hexdigest()]
        new['normalization']=old['normalization']
        output=(json.dumps(new,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        with (args.directory/f'{cohort}.json').open('xb') as f:
            f.write(output)
        print(cohort,sha256(output).hexdigest())


if __name__=='__main__':
    main()
