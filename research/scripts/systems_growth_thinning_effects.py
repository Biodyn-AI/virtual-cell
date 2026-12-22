"""988. Descriptive fixed-method contrasts from registered paired draws only."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.systems_growth_thinning_verify import OUT,v

PIN = 'ea6e2b3c5ee602623502403d2e18b451a71ca1ac6e9c059b770d6dcab5a3be30'
PAIRS = [('raw988','hard988'),('neighbors984','previous988'),('switch984','partner988'),
         ('low979','partner988'),('partner988','unthinned988'),('partner988','binary988')]


def compare(short,long,nd):
    gain = short[:,0]-short[:,1]
    fixed = long[:,0]-long[:,1]
    removed = gain[1:nd]
    return dict(gain=float(gain[0]),positive=int((removed>0.).sum()),omissions=len(removed),
                minimum=float(removed.min()),maximum=float(removed.max()),
                short_97_5=np.percentile(gain[nd:],[1.25,98.75]).tolist(),
                long_97_5=np.percentile(fixed,[1.25,98.75]).tolist())


def effects(scores,key):
    file = key+'.npz'
    with np.load(v.checked(OUT/'scores'/file,scores['files'][file])) as z:
        names = z['groups'].tolist()
        n = z['winners'].shape[1]
        nd = len(z['omissions'])
        short,long = z['gains'],z['fixed_draws']
    point = scores['panels'][key]['groups']
    contrasts = {}
    for before,after in PAIRS:
        indices = [names.index(k) for k in (before,after)]
        assert min(indices)>=n
        record = compare(short[:,indices],long[:,np.asarray(indices)-n],nd)
        v.near(record['gain'],point[before]['mae']-point[after]['mae'])
        contrasts[before+' to '+after] = record
    return contrasts


if __name__=='__main__':
    scores = json.loads(v.checked(OUT/'scores/summary.json',PIN).read_text())
    record = dict(study=988,scores=PIN,post_hoc=True,
                  panels={k:effects(scores,k) for k in scores['panels']},
                  code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = OUT/'effects.json'
    with path.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print(hashlib.sha256(path.read_bytes()).hexdigest())
