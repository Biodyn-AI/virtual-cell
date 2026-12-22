"""Issue family 213 or 214 predictions or run one participant without any other study inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from scripts import repeat_sparse_forest as forest
from scripts.repeat_sparse_calibration import columns, correct, forecasts, networks
from scripts.repeat_sparse_evaluate import arrays
from scripts.repeat_sparse_keys import INPUTS, SITES, TARGETS
from scripts.repeat_sparse_score import CONVENTIONAL, check_names, load_forecast, participants
from scripts.repeat_surface_evaluate import PUBLIC, verify_stage
from scripts.repeat_surface_network import GRID


def read(path):
    with np.load(path) as raw:
        if set(raw.files)!={'x','y','query','ids','reference_ids'}:
            raise ValueError('Expected only the five calibration packet fields')
        sample = dict(raw)
    arrays(sample)
    if (sample['ids'].shape!=(768,) or sample['reference_ids'].shape!=(128,)
            or len(set(sample['ids'])|set(sample['reference_ids']))!=896
            or len(sample['query'])!=768):
        raise ValueError('Invalid reference or query identifiers')
    return sample


def checked(path,digest,ids,names):
    with np.load(path) as block:
        labels = block['names'].tolist() if 'names' in block else names
        values = block['cdf']
        if values.ndim==3:
            values = values[None]
        if (labels!=names or block['source'].item()!=digest or not np.array_equal(ids,block['ids'])
                or values.shape!=(len(names),768,6,64) or not np.issubdtype(values.dtype,np.floating)
                or not (values.min()>=0 and values.max()<=1 and np.diff(values).min()>=-1.e-5)):
            raise ValueError('Inconsistent comparison predictions')
    return dict(zip(names,values.astype(np.float32),strict=True))


def study(protocol):
    if protocol==213:
        return SITES,'sparse'
    if protocol==214:
        from scripts.repeat_additional_keys import SITES as sites
        return sites,'pooled'
    raise ValueError('Unknown study')


def load_state(folder,*,benchmarks=True,protocol=213):
    study(protocol)
    loader = networks
    if protocol==214:
        from scripts.repeat_pooled_fit import load as loader
    spec = json.loads((folder/'fit.json').read_bytes())
    models,hashes = loader(folder,benchmarks=benchmarks)
    if not benchmarks:
        # Two unadapted masked models are comparison-only. Neither enters the correction.
        spec['methods'] = (['pooled'] if protocol==214 else
                           [k for k in spec['methods'] if k not in ('stable_masked','spectrum_masked','masked')])
        spec['hashes'] = {k:v for k,v in spec['hashes'].items() if not k.endswith('_marker')}
    if hashes!=spec['hashes']:
        raise ValueError('Require matching historical weights')
    return models,spec


def personalized(state,sample,*,protocol=213):
    study(protocol)
    models,spec = state
    if protocol==214:
        from scripts.repeat_pooled_fit import design,predict
        field,base,terms = design(models,sample)
        output = predict(field,base,terms,spec['prior'],spec['deploy'],
                         benchmarks=spec['methods']!=['pooled'])
        if list(terms)!=spec['names'] or list(output)!=spec['methods']:
            raise ValueError('Unexpected pooled feature or model order')
        return output
    field,ref,errors = forecasts(models,sample)
    base,terms = columns(field,sample,ref,errors)
    field['sparse'] = correct(base,terms,spec['deploy'])
    if list(terms)!=spec['names'] or list(field)!=spec['methods']:
        raise ValueError('Unexpected learned feature or model order')
    return field


def predict(folder,path,target,*,protocol=213):
    """This path never needs a public competitor prediction or a second participant."""
    sample = read(path)
    _,nominee = study(protocol)
    state = load_state(folder,benchmarks=False,protocol=protocol)
    cdf = personalized(state,sample,protocol=protocol)[nominee]
    with target.open('xb') as f:
        np.savez_compressed(f,ids=sample['ids'],cdf=cdf,inputs=INPUTS,markers=TARGETS,
                            source=sha256(path.read_bytes()).hexdigest(),grid=GRID)


def isolated(folder,path,target,ids,forecast,*,protocol=213):
    if not target.exists():
        subprocess.run([sys.executable,'-B','-m','scripts.repeat_sparse_issue','predict',
                        folder,path,target,'--protocol',str(protocol)],check=True)
    with np.load(target) as packet:
        if (packet['markers'].tolist()!=list(TARGETS) or packet['inputs'].tolist()!=list(INPUTS)
                or not np.array_equal(packet['ids'],ids) or not np.array_equal(packet['grid'],GRID)
                or packet['source'].item()!=sha256(path.read_bytes()).hexdigest()
                or packet['cdf'].dtype!=np.float32 or not np.array_equal(packet['cdf'],forecast)):
            raise ValueError('Standalone prediction did not match the issued forecast')
        return sha256(packet['cdf'].tobytes()).hexdigest()


def issue(root,site,*,protocol=213):
    sites,nominee = study(protocol)
    if site not in sites:
        raise ValueError('Unregistered study site')
    if (root/'authorized.json').exists() or (root/'outcomes').exists():
        raise ValueError('Sealed forecast banks cannot change')
    roster = json.loads((root/(site+'.json')).read_bytes())['donors']
    files,_ = participants(root,site,roster)
    if sorted((root/'calibration').glob(site+'-*.npz'))!=files:
        raise ValueError('Inconsistent initial inventory')
    for folder in ('final','standalone'):
        (root/folder).mkdir(exist_ok=True)
    state = load_state(root/'weights',protocol=protocol)
    trained = forest.fit(root/'training')
    methods = [*CONVENTIONAL,'history_forest','history_recalibrated',*state[1]['methods']]
    check_names(methods,protocol=protocol)
    bank = dict(methods=methods,nominee=nominee,entries={},cli={})
    for path in files:
        sample = read(path)
        key,ids = path.stem,sample['ids']
        digest = sha256(path.read_bytes()).hexdigest()
        if digest!=roster[key]['calibration_sha256']:
            raise ValueError('Changed calibration packet')
        field = checked(root/'traditional'/path.name,digest,ids,list(CONVENTIONAL[:33]))
        for engine in PUBLIC:
            field.update(checked(root/'public'/engine/path.name,digest,ids,[engine]))
        field.update(checked(root/'cytovi'/path.name,digest,ids,['cytovi']))
        field.update(forest.predict(trained,sample))
        field.update(personalized(state,sample,protocol=protocol))
        if list(field)!=methods:
            raise ValueError('Inconsistent participants or competitors')
        predictions = np.stack(list(field.values())).astype(np.float32)
        bank['entries'][key] = sha256(predictions.tobytes()).hexdigest()
        target = root/'final'/path.name
        if not target.exists():
            with target.with_suffix('.partial').open('wb') as stream:
                np.savez_compressed(stream,source=digest,names=methods,ids=ids,cdf=predictions)
            target.with_suffix('.partial').replace(target)
        _,stored = load_forecast(root,path,bank)
        bank['cli'][key] = isolated(root/'weights',path,root/'standalone'/path.name,ids,stored[-1],protocol=protocol)
        print(site,len(bank['entries']),len(methods),flush=True)
    target = root/(site+'_bank.json')
    if not target.exists():
        target.write_text(json.dumps(bank,indent=2)+'\n')
    if json.loads(target.read_bytes())!=bank:
        raise ValueError('Inconsistent bank record')


def verify_banks(root,*,protocol=213):
    """Require the actual ordered distributions and their signed files before authorization."""
    if not __debug__ or verify_stage(root,'issued')['stage']!='issued':
        raise ValueError('Missing issuance receipt')
    sealed = {row.split('  ',1)[1] for row in (root/'issued.sha256').read_text().splitlines()}
    required = set()
    hashes,common = {},None
    sites,nominee = study(protocol)
    for site in sites:
        path = root/(site+'_bank.json')
        hashes[site] = sha256(path.read_bytes()).hexdigest()
        bank = json.loads(path.read_bytes())
        check_names(bank['methods'],protocol=protocol)
        if (bank['nominee']!=nominee or set(bank['cli'])!=set(bank['entries'])
                or (common is not None and bank['methods']!=common)):
            raise ValueError('Inconsistent sealed bank definition')
        common = bank['methods']
        paths,_ = participants(root,site,bank['entries'])
        required.update([path.name,site+'.json'])
        for folder in ('calibration','final','standalone'):
            if sorted(p.name for p in (root/folder).glob(site+'-*.npz'))!=[p.name for p in paths]:
                raise ValueError('Incomplete prediction inventory')
            required.update(folder+'/'+p.name for p in paths)
        if not required<=sealed:
            raise ValueError('Unsigned inventory')
        for source in paths:
            sample = read(source)
            _,cdf = load_forecast(root,source,bank)
            single = root/'standalone'/source.name
            result = isolated(root/'weights',source,single,sample['ids'],cdf[-1],protocol=protocol)
            if bank['cli'][source.stem]!=result:
                raise ValueError('Incorrect standalone digest')
    return hashes


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest='task',required=True)
    single = tasks.add_parser('predict')
    single.add_argument('weights',type=Path)
    single.add_argument('packet',type=Path)
    single.add_argument('destination',type=Path)
    all_methods = tasks.add_parser('issue')
    all_methods.add_argument('root',type=Path)
    all_methods.add_argument('site')
    for task in (single,all_methods):
        task.add_argument('--protocol',type=int,choices=(213,214),default=213)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.task=='predict':
        predict(args.weights,args.packet,args.destination,protocol=args.protocol)
    else:
        issue(args.root,args.site,protocol=args.protocol)
