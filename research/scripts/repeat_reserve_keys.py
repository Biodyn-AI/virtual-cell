"""Verify Newcastle identifiers against E-MTAB-10026 and the released atlas metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import h5py


SOURCE = 'https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-10026'
# Bind just the published identifier pairs, independent of changes to the archive's page layout.
PAIRS_SHA256 = 'c2291bb0130bcf4cecc3acd66493cb18ba9e6f3c41dc19356c6a984ff1500312'
KEYS_SHA256 = '34545a851bbef66d5fc70996171fd71aabac8eac5ec301c7901e91fa421364ba'


def pairs(node):
    """Extract only the two identifier fields from the nested BioStudies tables."""
    if isinstance(node, dict):
        if node.get('type') == 'Characteristics Table':
            keys = {item['name']:item['value'] for item in node['attributes']
                    if item['name'] in ('individual','sequence pool')}
            if 'sequence pool' in keys:
                yield keys['individual'], keys['sequence pool']
            return
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            yield from pairs(item)


def initial_samples(path):
    with h5py.File(path,'r') as atlas:
        obs = atlas['obs']
        def labels(field):
            codes = obs[field][:]
            categories = obs['__categories/'+field].asstr()[:]
            if codes.min()<0 or codes.max()>=len(categories):
                raise ValueError('Unresolved atlas label')
            return categories[codes]
        keep = (labels('Site')=='Ncl') & (labels('Resample')=='Initial')
        return set(labels('sample_id')[keep])


def validate(keys):
    if (len(keys)!=56 or len(set(keys.values()))!=56
            or any(not re.fullmatch(r'MH[0-9]{7}|newcastle[0-9]{2}',key) for key in keys)
            or any(not re.fullmatch(r'C-[0-9]{4}',person) for person in keys.values())):
        raise ValueError('Expected 56 distinct Newcastle samples and participants')


def select(records, initial):
    # In this arm a sequence pool is one specimen. IVLPS samples also carry the Initial flag.
    selected = [(sample,person) for person,sample in records if sample in initial]
    if len(initial)!=68 or len(selected)!=68 or {s for s,p in selected}!=initial:
        raise ValueError('Incomplete or ambiguous initial-sample linkage')
    keys = {s:p for s,p in selected if not re.fullmatch(r'IVLPS-[0-9]+',p)}
    validate(keys)
    return keys


def load_keys(path):
    """Return {atlas sample_id: published individual} from the verified offline file."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=KEYS_SHA256:
        raise ValueError('Newcastle identifier digest mismatch')
    keys = json.loads(raw)
    validate(keys)
    return keys


def build(atlas, output):
    with urllib.request.urlopen(SOURCE,timeout=60) as stream:
        records = sorted(pairs(json.load(stream)))
    raw = json.dumps(records,separators=(',',':')).encode()
    if len(records)!=143 or hashlib.sha256(raw).hexdigest()!=PAIRS_SHA256:
        raise ValueError('Published study keys changed')
    keys = select(records, initial_samples(atlas))
    payload = (json.dumps(keys,sort_keys=True,indent=2)+'\n').encode()
    if hashlib.sha256(payload).hexdigest()!=KEYS_SHA256:
        raise ValueError('Unexpected Newcastle crosswalk')
    if not output.exists():
        with output.open('xb') as stream:
            stream.write(payload)
    print('Verified',len(load_keys(output)),'Newcastle participants',KEYS_SHA256)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('atlas',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    build(args.atlas,args.output)
