"""Study 816. Emit one control pair per packet, without exposure columns or labels."""
import hashlib
import json
import sys

import numpy as np

from scripts import systems_serum_roster as roster
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_split import split_axis

ROOT = BASE/'2026-12-18-systems-redistribution-blind-inputs'
SITES = {'drug':{'NYU':2, 'MontrealC':3, 'MontrealD':3}, 'state':{'Brown':3, 'Leuven':3}}
SOURCE = {
    'drug': (811,'1915feedcdc4b8d7514ab1a8180ab1c53260875d7c835cbf11e7ae6c45ef4000',
             '8055723d438696302079358548ca735a58667f5e5e04af29c6cce544a25981df'),
    'state': (814,'0e0b77e9e5282d921a9bb33250108f67fa1b3c461db56e1d192c70890686b0f8',
              '1855c1ad8bf0b3241add8764950924d3bb6629c2ce0607ed5d8e768964569416')}
LOCKS = {'812':'73c9142f41b97d5dfabe8c458a9b33c7b49e77d278a986830a5c00f45fa8c24b',
         '813':'503a00257b56501452e5a414b4866ff268b86374cca93f35386e1852c23286fd'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def preflight(root,lock,repo=REPO):
    manifest = root/'frozen.sha256'
    require(sha(manifest)==lock,'Wrong lock')
    seen = set()
    for line in manifest.read_text().splitlines():
        pin,name = line.split('  ',1)
        path = root/name
        require(name not in seen and path.resolve().is_relative_to(root) and sha(path)==pin,
                'Changed freeze')
        seen.add(name)
    require({'plan.md','program.json'}<=seen,'Missing method definition')
    program = json.loads((root/'program.json').read_text())
    require(program and all(sha(repo/name)==pin for name,pin in program.items()),'Source changed')
    return program


def packet(axis,chromosomes,raw,r,k):
    require(axis.ndim==1 and axis.dtype.kind in 'iu' and 10000<=len(axis)<=19301
            and 0<=axis[0]<=axis[-1]<len(chromosomes)==19301 and np.all(axis[1:]>axis[:-1]),
            'Invalid coding axis')
    chrom = chromosomes[axis]
    require(len(set(chrom))>=20 and r in (2,3) and k in range(r)
            and raw.shape==(len(axis),2,2,r),'Insufficient coverage or unexpected layout')
    # A basic slice is a view into all of raw. Copy before returning to the writer.
    pair = raw[:,0,:,k].copy()
    require(pair.dtype.kind in 'iuf' and np.isfinite(pair).all() and (pair>=0).all()
            and (pair<2**53).all() and (pair==np.floor(pair)).all(),'Invalid count')
    return dict(common=axis,chromosome=chrom,groups=split_axis(chrom),pair=pair)


def issue(experiment,lock):
    code = preflight(ROOT,lock)
    study,pin,acquisition_lock = SOURCE[experiment]
    source = BASE/('2026-12-18-systems-redistribution-external-'+experiment)
    original = receipt(source/'issued'/'issued.json',pin)
    require(original['study']==study and original['synthetic'] is False
            and original['locks']==LOCKS and original['lock']==acquisition_lock
            and sha(source/'frozen.sha256')==acquisition_lock
            and set(original['files'])=={site+'.npz' for site in SITES[experiment]},
            'Unrecognized acquisition')
    chrom = np.asarray(roster.reference().chromosome)
    dest = ROOT/experiment/'issued'
    dest.mkdir(parents=True)
    first,files = None,{}
    for site,r in SITES[experiment].items():
        path = source/'issued'/(site+'.npz')
        require(sha(path)==original['files'][path.name],'Changed acquisition')
        with np.load(path,allow_pickle=False) as archive:
            require(set(archive)=={'common','raw'},'Wrong input')
            axis,raw = archive['common'],archive['raw']
        if first is None:
            first = axis
        require(np.array_equal(first,axis),'Changed common genes')
        for k in range(r):
            entries = packet(axis,chrom,raw,r,k)
            member = dest/f'{site}_{k}.npz'
            with member.open('xb') as stream:
                np.savez_compressed(stream,**entries)
            with np.load(member,allow_pickle=False) as saved:
                require(set(saved)==set(entries) and all(np.array_equal(saved[key],value)
                        for key,value in entries.items()),'Failed round trip')
            files[member.name] = sha(member)
    require(code==preflight(ROOT,lock),'Changed program')
    record = dict(study=816,experiment=experiment,acquisition=pin,lock=lock,code=code,
                  sites=SITES[experiment],files=files,synthetic=False)
    with (dest/'issued.json').open('x') as out:
        print(json.dumps(record,indent=2,sort_keys=True),file=out)
    return sha(dest/'issued.json')


if __name__=='__main__':
    for task in SITES:
        print(task,issue(task,sys.argv[1]),flush=True)
