"""Requery independently grouped Broad Avana gene/recipient axes and compare every value with the archived array."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np

MATRIX_URL = 'https://depmap.org/portal/breadbox/datasets/matrix/fb09c6db-3ea3-4647-9c92-100b6cbda9e0?strict=true'


def verify(study, group):
    roster=json.loads((study/'roster_seal.json').read_text())
    if group=='primary' and not (study/'forecast_seal.json').is_file():
        raise ValueError('The numerical predictions must be sealed before independent receiving measurements can be requested')
    samples=[r['screen'] for r in roster[group]]
    if set(samples)&{r['screen'] for r in roster['primary' if group=='development' else 'development']}:
        raise ValueError('Development and receiving patients overlap')
    with np.load(study/('inputs.npz' if group=='development' else 'held.npz')) as saved:
        genes=[roster['genes'][k] for k in saved['genes']]
        expected=saved['train_y' if group=='development' else 'fitness']
        if group=='primary':np.testing.assert_equal(saved['ids'],samples)
    def fetch(start):
        # Reverse both axes and use a different block length from the original release requests.
        keys=genes[start:start+347][::-1];body={'samples':samples[::-1],'sample_identifier':'id','features':keys,'feature_identifier':'id'}
        encoded=json.dumps(body).encode();request=Request(MATRIX_URL,method='POST',data=encoded,headers={'Accept':'application/json','Content-Type':'application/json','Accept-Encoding':'gzip','User-Agent':'VirtualCellProject/1.0'})
        for attempt in range(4):
            try:
                with urlopen(request,timeout=90) as response:raw=response.read()
                break
            except OSError:
                if attempt==3:raise
                time.sleep(2**(attempt+1))
        parsed=json.loads(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)
        if set(parsed)!=set(keys) or any(set(row)!=set(samples) for row in parsed.values()):raise ValueError('The live response changed axes')
        block=np.array([[parsed[g][s] for g in reversed(keys)] for s in samples],dtype=float)
        np.testing.assert_array_equal(block,expected[:,start:start+len(keys)])
        return {'first':start,'genes':len(keys),'response_sha256':hashlib.sha256(raw).hexdigest()}
    with ThreadPoolExecutor(4) as threads: blocks=list(threads.map(fetch,range(0,len(genes),347)))
    receipt={'utc':datetime.now(timezone.utc).isoformat(),'group':group,'patients':len(samples),'genes':len(genes),'exact_values':int(expected.size),'release_url':MATRIX_URL,'blocks':blocks}
    (study/f'source_replay_{group}.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('study',type=Path);parser.add_argument('group',choices=['development','primary']);args=parser.parse_args();verify(args.study,args.group)
