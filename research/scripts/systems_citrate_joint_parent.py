"""Authenticate study 579 and reconstruct every earlier donor loss."""
import csv
import gzip
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OLDER = '2026-12-18-citrate-common'
MANIFEST = '021fd34c396459dbb46cd44cef9e2b7c950832bde8ade01b1b5b619a93336419'
RELEASE = '16abacac288c78a7e5f826c252d78d1146e214e973e37a1fa4105141cef05951'
SITES = ('Michigan','Texas','Kidney')
COUNTS = dict(zip(SITES,(826086,826086,851028),strict=True))


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1048576):
            h.update(chunk)
    return h.hexdigest()


def source(root,mode):
    """Call the historical chain on its original pinned input locations."""
    require(__debug__ and mode in ('fits','scores'),'Require validation and valid mode')
    record = json.loads((REPO/'results/repeat_citrate_common_recovery.json').read_bytes())
    original = Path(record['historical']['snapshot'])
    backup = root.parent/'backups/2026-12-06-repeat-study'
    require(original.parent==backup/'published_release_copies','Wrong receipt location')
    sys.path.insert(0,str(backup))
    from create_recovery import verify_signed_receipt,signer_fingerprint
    verify_signed_receipt(original,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    signed = original/'data/historical.sha256'
    require(digest(signed)==RELEASE,'Unverified parent')
    folder = root/OLDER
    require(digest(folder/'SHA256SUMS')==MANIFEST,'Unknown prior inventory')
    pins = dict(row.split('  ',1)[::-1] for row in signed.read_text().splitlines())
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        h,k = line.split('  ',1)
        if k.endswith('.py') or mode=='scores' or k.endswith(('_pred.npz','issued.json')):
            require(h==pins[OLDER+'/'+k]==digest(folder/k),'Changed '+k)
    sys.path.insert(0,str(folder))
    import issue579
    require(issue579.ROOT==folder,'Wrong parent')
    issue579.gate()
    if mode=='scores':
        import collect579r
        collect579r.verify_parent()
    return issue579.authenticate(mode)


def singles(names,loss,previous,chosen,errors,d):
    """Recover every individual in original order including 579."""
    indices = list(previous)+[len(names)-1]
    mapping = {k:i for i,k in enumerate(chosen)}
    require(all(names[j] in mapping for j in indices),'Missing individual')
    residuals = errors[:,[mapping[names[j]] for j in indices]]
    tv = .5*abs(residuals).sum(2)
    replay = np.stack([tv[d==i].mean(0) for i in np.unique(d)])
    require(np.max(abs(replay-loss[:,indices]))<1.e-12,'Incorrect donor aggregation')
    return residuals


def cache(dest):
    parent,_,chain = source(dest.parent,'scores')
    import assess579r as comparison
    print(chain[-2].scoring.__file__,chain[-2].previous.replay.__file__,flush=True)
    records = {}
    for site in SITES:
        d,k,m,_,truth,roster,_,_,people,keep = parent.inspect_site(site,chain)
        print(site,len(people),len(keep),flush=True)
        bank = comparison.bank(site,chain)
        labels,loss,sets,chosen,err = bank[:5]
        require(len(labels)==COUNTS[site] and len(people)==len(loss),'Incorrect field size')
        individuals = sets['individuals'].tolist()
        residuals = singles(labels,loss,individuals,chosen,err,d[keep])
        require(k[keep].all() and np.array_equal(np.unique(d[keep]),people),'Unpaired specimen')
        previous = dest.parent/OLDER/(site+'_points.csv.gz')
        with gzip.open(previous,'rt') as f:
            points = np.fromiter((float(r['loss']) if r['method']==name and r['site']==site else np.nan
                                  for name,r in zip(labels,csv.DictReader(f),strict=True)),float)
        gap = np.max(abs(loss.mean(0)-points))
        require(gap<2.e-12,'Point mismatch')
        packet = dest/(site+'_prior.npz')
        with packet.open('xb') as f:
            np.savez(f,d=d[keep],y=truth[keep],m=m[keep],rows=keep,roster=roster,
                     loss=loss,individuals=individuals+[len(labels)-1],public=sets['public'],
                     ingredients=sets['ingredients'],err=residuals)
        records[site] = dict(file=digest(packet),table=digest(previous),rows=len(keep),
                             people=len(people),count=len(labels),gap=gap,donor_gap=bank[9])
        print(site,records[site],flush=True)
        del labels,loss,sets,chosen,err,bank,residuals
    path = dest/'history.json'
    with path.open('x') as out:
        json.dump(dict(parent=RELEASE,sites=records,code=digest(Path(__file__))),out,indent=2,allow_nan=False)
    print('Verified',digest(path),flush=True)


if __name__=='__main__':
    cache(Path(sys.argv[1]).resolve())
