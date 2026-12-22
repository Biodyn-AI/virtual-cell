"""Family 215. Project two signed family 213 banks onto the first 16 references."""
import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from numpy.lib import format

from scripts.repeat_panel_holdout import digest, save
from scripts.repeat_reserve_packets import check_design
from scripts.repeat_sparse_keys import SITES
from scripts.repeat_sparse_score import CONVENTIONAL, participants


TAIL = ['limited','starting_short','stack','shape','reliability']
REFERENCE = {'x':(128,7),'y':(128,6),'reference_ids':(128,)}


def design(root):
    if not __debug__:
        raise ValueError('Active design assertions required')
    try:
        check_design(root)
    except AssertionError as error:
        raise ValueError('Changed frozen design') from error


def stage(folder,name):
    """Signatures are checked externally. Never open unrelated parent artifacts."""
    receipt = json.loads((folder/f'{name}.json').read_bytes())
    path = folder/f'{name}.sha256'
    if receipt['stage']!=name or receipt['release']!=digest(path):
        raise ValueError(f'Changed {name} manifest')
    hashes = {}
    for row in path.read_text().splitlines():
        sha,key = row.split('  ',1)
        if key in hashes or not re.fullmatch('[a-f0-9]{64}',sha):
            raise ValueError(f'Invalid {name} manifest')
        hashes[key] = sha
    return hashes


def signed(folder,key,*manifests):
    path = folder/key
    if not all(key in manifest for manifest in manifests) or path.is_symlink():
        raise ValueError(f'Missing signed file {key}')
    actual = digest(path)
    if any(manifest[key]!=actual for manifest in manifests):
        raise ValueError(f'Changed signed file {key}')
    return path


def rosters(folder,inputs,*other):
    records = {}
    for site in SITES:
        path = signed(folder,site+'.json',inputs,*other)
        records[site] = json.loads(path.read_bytes())
        donors = records[site]['donors']
        if any(not re.fullmatch(site+'-[a-f0-9]{16}',key) for key in donors):
            raise ValueError('Invalid participant token')
        participants(folder,site,donors)
        for key,entry in donors.items():
            filename = 'calibration/'+key+'.npz'
            signed(folder,filename,inputs,*other)
            if inputs[filename]!=entry['calibration_sha256']:
                raise ValueError('Calibration digest disagrees with roster')
    return records


def source_rosters(parent,root):
    # The short design pins the parent's earlier receipt before either study opens.
    receipt = json.loads((root/'parent_inputs.json').read_bytes())
    if (receipt!=json.loads((parent/'inputs.json').read_bytes())
            or receipt['release']!=digest(root/'parent_inputs.sha256')):
        raise ValueError('Different parent input release')
    return rosters(parent,stage(parent,'inputs'))


def inventory(root,folder,records):
    expected = {key+'.npz' for site in SITES for key in records[site]['donors']}
    if {p.name for p in (root/folder).glob('*.npz')}!=expected:
        raise ValueError(f'Unexpected {folder} inventory')


def authorize(root):
    """Verify both complete issuances before allowing either site's outcome stage."""
    design(root)
    auth = json.loads((root/'authorized.json').read_bytes())
    receipts = auth.get('verified')
    stages = ('parent_inputs','design','inputs','advance','timing','issued')
    if (set(auth['banks'])!=set(SITES) or not auth.get('utc')
            or not isinstance(receipts,list) or len(receipts)!=7
            or receipts[:-1]!=[json.loads((root/f'{s}.json').read_bytes()) for s in stages]
            or receipts[-1].get('stage')!='scored'):
        raise ValueError('Both verified bank receipts required')
    inputs,issued = stage(root,'inputs'),stage(root,'issued')
    for name in ('inputs','advance','timing'):
        for suffix in ('json','sha256'):
            signed(root,f'{name}.{suffix}',issued)
    records = rosters(root,inputs,issued)
    for folder in ('calibration','final','standalone'):
        inventory(root,folder,records)
    common = None
    for site in SITES:
        key = site+'_bank.json'
        bank = json.loads(signed(root,key,issued).read_bytes())
        names = bank['methods']
        if (issued[key]!=auth['banks'][site] or bank['nominee']!='reliability'
                or len(names)!=76 or len(set(names))!=76 or names[-5:]!=TAIL
                or tuple(names[:39])!=CONVENTIONAL or common is not None and names!=common
                or any(not k.strip() or '+' in k or k.startswith(('25:','75:','uk:')) for k in names)):
            raise ValueError('Incorrect or inconsistent forecast roster')
        common = names
        donors = records[site]['donors']
        for field in ('entries','cli'):
            if (bank[field].keys()!=donors.keys()
                    or not all(re.fullmatch('[a-f0-9]{64}',s) for s in bank[field].values())):
                raise ValueError('Unmatched deployment or bank entry')
        for token in donors:
            for folder in ('final','standalone'):
                signed(root,f'{folder}/{token}.npz',issued)


def prefix(archive,key):
    """Decode only the first 16 rows of the signed C-order NPY member."""
    with archive.open(key+'.npy') as stream:
        version = format.read_magic(stream)
        reader = {(1,0):format.read_array_header_1_0,(2,0):format.read_array_header_2_0}.get(version)
        if reader is None:
            raise ValueError('Unexpected packet header')
        shape,fortran,dtype = reader(stream)
        if (fortran or shape!=REFERENCE[key]
                or (dtype.kind!='U' if key=='reference_ids' else dtype!=np.int32)):
            raise ValueError('Invalid source reference array')
        rows = (16,*shape[1:])
        raw = stream.read(int(np.prod(rows))*dtype.itemsize)
        return np.frombuffer(raw,dtype=dtype).reshape(rows)


def calibration(path):
    with np.load(path) as source, ZipFile(path) as archive:
        if sorted(source.files)!=['ids','query','reference_ids','x','y']:
            raise ValueError('Unexpected source fields')
        packet = {key:prefix(archive,key) for key in REFERENCE}
        packet.update(ids=source['ids'],query=source['query'])
    ids,query = packet['ids'],packet['query']
    if (ids.shape!=(768,) or ids.dtype.kind!='U' or query.shape!=(768,7) or query.dtype!=np.int32
            or len(set(ids)|set(packet['reference_ids']))!=784
            or any(packet[k].min()<0 for k in ('x','y','query'))
            or any(np.any(packet[k].sum(1)==0) for k in ('x','query'))):
        raise ValueError('Invalid source counts or identifiers')
    return packet


def compare(path,expected):
    with np.load(path) as actual:
        if sorted(actual.files)!=sorted(expected):
            raise ValueError('Changed packet fields')
        for key,value in expected.items():
            saved = actual[key]
            if saved.dtype!=value.dtype or not np.array_equal(saved,value):
                raise ValueError(f'Changed {path.name} array {key}')


def aligned(parent,root):
    """Independently match every original selected row and every donor descriptor."""
    records = source_rosters(parent,root)
    inventory(root,'calibration',records)
    queries = {}
    for site,record in records.items():
        for key,entry in record['donors'].items():
            path = root/'calibration'/(key+'.npz')
            with ZipFile(parent/'calibration'/path.name) as archive, np.load(parent/'calibration'/path.name) as old:
                compare(path,dict(ids=old['ids'],query=old['query'],x=prefix(archive,'x'),
                                  y=prefix(archive,'y'),reference_ids=prefix(archive,'reference_ids')))
                queries[key] = old['ids']
            entry['calibration_sha256'] = digest(path)
        if json.loads((root/(site+'.json')).read_bytes())!=record:
            raise ValueError('Changed site roster, batch, participant or calibration hash')
    return records,queries


def targets(parent,root,queries):
    verified = json.loads((root/'authorized.json').read_bytes())['verified']
    if verified[-1]!=json.loads((parent/'scored.json').read_bytes()):
        raise ValueError('Different parent outcome release')
    scored = stage(parent,'scored')
    packets = {}
    for token,ids in queries.items():
        with np.load(signed(parent,f'outcomes/{token}.npz',scored)) as old:
            if sorted(old.files)!=['ids','y'] or not np.array_equal(old['ids'],ids) or old['ids'].dtype!=ids.dtype:
                raise ValueError('Changed query alignment')
            y = old['y']
            if y.shape!=(768,6) or y.dtype!=np.int32 or y.min()<0:
                raise ValueError('Invalid released counts')
            packets[token] = dict(ids=ids,y=y)
    return packets


def audit(parent,root,*,outcomes=False):
    if outcomes:
        authorize(root)
    else:
        design(root)
    records,queries = aligned(parent,root)
    if outcomes:
        inventory(root,'outcomes',records)
        for token,packet in targets(parent,root,queries).items():
            compare(root/'outcomes'/(token+'.npz'),packet)
    report = {}
    for site,record in records.items():
        n = len(record['donors'])
        report[site] = dict(participants=n,visible_values=n*784*7,reference_values=n*16*6)
        if outcomes:
            report[site].update(query_cells=n*768,query_values=n*768*6)
    return report


def extract(parent,root,*,outcomes=False):
    if outcomes:
        authorize(root)
        records,queries = aligned(parent,root)
        pending = targets(parent,root,queries)
        folder = root/'outcomes'
    else:
        design(root)
        if (root/'authorized.json').exists() or (root/'outcomes').exists():
            raise ValueError('Already released')
        records = source_rosters(parent,root)
        pending = {key:calibration(parent/'calibration'/(key+'.npz'))
                   for site in SITES for key in records[site]['donors']}
        folder = root/'calibration'
    folder.mkdir(exist_ok=True)
    for key,packet in pending.items():
        target = folder/(key+'.npz')
        if target.exists():
            compare(target,packet)
        else:
            save(target,packet)
    inventory(root,folder.name,records)
    if not outcomes:
        for site,record in records.items():
            for key,entry in record['donors'].items():
                entry['calibration_sha256'] = digest(folder/(key+'.npz'))
            path = root/(site+'.json')
            if not path.exists():
                path.write_text(json.dumps(record,indent=2)+'\n')
            if json.loads(path.read_bytes())!=record:
                raise ValueError('Changed participant selection')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent',type=Path)
    cli.add_argument('root',type=Path)
    cli.add_argument('--outcomes',action='store_true')
    args = cli.parse_args()
    extract(args.parent,args.root,outcomes=args.outcomes)
