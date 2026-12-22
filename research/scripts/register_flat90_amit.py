"""Register Amit's shallow array coverage without accessing intensities or detection calls."""
import argparse
import csv
from score_flat90_transfer import HGNC_SHA, REG, RESULTS, Path, broad, read_json, require, save, sha, verified
from score_gse6784_pulses import PLATFORM


def register(raw):
    frozen = read_json(REG)['genes']
    with verified(raw,'hgnc_complete_set.txt',HGNC_SHA).open() as stream:
        entrez = {row['symbol']:row['entrez_id'] for row in csv.DictReader(stream,delimiter='\t')
                  if row['symbol'] in frozen and not frozen[row['symbol']]['quarantine'] and row['status']=='Approved'}
    require(len(entrez)==89 and all(entrez.values()),'Amit resolved gene identities')
    platform = verified(raw,PLATFORM[0].split('/')[-1],PLATFORM[2])
    probes = broad.map_probes(platform.read_bytes(),entrez)
    return dict(series='GSE6784',minutes=[0,20,40,60,120,240,480],deprivation_hours=24,bolus_nM=3.12,
                platform_sha256=PLATFORM[2],hgnc_sha256=HGNC_SHA,stage1_registration_sha256=sha(REG),
                protocol_sha256=sha(RESULTS.parent/'docs/FLAT90_AMIT_RESERVE.md'),quarantined=['CDH1'],
                entrez=entrez,probes=probes)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    save(RESULTS/'flat90_amit_registration.json.gz',register(parser.parse_args().raw))
