"""Apply the existing H1 joint and published Liu donor pipeline to new guide names."""
import argparse
import gzip
import json
from pathlib import Path

from competitive_wtc11 import freeze
from ucla_npc_score import digest


def run(archive, spec, output):
    targets = json.loads(spec.read_text())['queries']
    roster = output/'roster.tsv.gz'
    with gzip.open(roster,'wt') as f:
        f.write('protospacer_ID\n' + ''.join(t+':guide\n' for t in targets))
    freeze(archive/'package',archive/'upstream',roster,spec,output)
    bank = output/'forecasts.npz'
    print('H1 and Liu',digest(bank),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('archive','spec','output'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    run(args.archive,args.spec,args.output)
