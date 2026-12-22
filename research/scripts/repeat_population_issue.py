"""Issue all registered family 211 forecasts and require exact one-packet reproduction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts import panel_population_predictor as cli
from scripts import repeat_panel_consensus as consensus
from scripts import repeat_population as population
from scripts.repeat_panel_issue import assemble
from scripts.repeat_panel_scores import load_forecast
from scripts.repeat_reserve_packets import ARCHIVES, check_design
from scripts.repeat_surface_confirmation import roster
from scripts.repeat_surface_confirmation_sensitivity import WEIGHTS
from scripts.repeat_surface_depth_issue import issue as issue_depth


def extend(existing,sample,previous,updated,errors,weights):
    # The visible-only network is identical in both banks. Count each setting once.
    for key in ('context','short_context'):
        np.testing.assert_array_equal(previous[key],updated[key])
    field = dict(existing)
    field.update({k+'_5':v for k,v in previous.items() if k not in ('context','short_context')})
    return cli.apply(field,sample,updated,errors,weights)


def issue(root,site):
    if (root/'outcomes').exists() or (root/'authorized.json').exists():
        raise ValueError('Already released')
    check_design(root)
    paths,_ = roster(root,site)
    base = root/(site+'_initial.json')
    target = root/(site+'_bank.json')
    if not base.exists():
        record = json.loads(target.read_bytes())
        if len(record['methods'])!=65 or len(record['entries'])!=len(paths):
            raise ValueError('Missing historical predictions')
        target.rename(base)
    original = json.loads(base.read_bytes())
    spec = json.loads(cli.SPEC.read_bytes())
    prior = json.loads(cli.prior.SPEC.read_bytes())
    previous = population.models(root,5,spec['hashes'])
    updated = population.models(root,7,spec['hashes'])
    learned = consensus.models(root/'training','none',prior['hashes'])
    adaptive = json.loads(Path('results/repeat_panel_weight_check.json').read_bytes())
    historical = json.loads(WEIGHTS.read_bytes())
    depth = json.loads(Path('results/repeat_surface_depth_coefficients.json').read_bytes())
    issue_depth(root,root/'depth',depth,site)
    bank = dict(nominee='population',entries={},cli={})
    (root/'final').mkdir(exist_ok=True)
    for path in paths:
        old = assemble(root,path,original,prior['weights'],learned,adaptive,historical)
        field = dict(zip(old['names'],old.pop('cdf'),strict=True))
        sample = cli.prior.read_packet(path)
        five,_ = population.additional(previous,sample)
        seven,errors = population.additional(updated,sample)
        full = extend(field,sample,five,seven,errors,spec['weights']['deploy'])
        if (len(full)!=120 or list(full)!=bank.setdefault('methods',list(full))
                or list(full)[-1]!=bank['nominee']):
            raise ValueError('Changed method ordering')
        arrays = np.stack(list(full.values()))
        bank['entries'][path.stem] = hashlib.sha256(arrays.tobytes()).hexdigest()
        dest = root/'final'/path.name
        if not dest.exists():
            temporary = dest.with_suffix('.partial')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,ids=old['ids'],source=old['source'],names=list(full),cdf=arrays)
            temporary.replace(dest)
        del arrays,full,field,old
        _,stored = load_forecast(root,path,bank)
        deployed = cli.predict(root,path,cached_kumo=root/'public/kumo'/path.name)
        np.testing.assert_array_equal(deployed['cdf'],stored[-1])
        bank['cli'][path.stem] = hashlib.sha256(deployed['cdf'].tobytes()).hexdigest()
        del stored
        print('matched',path.stem,flush=True)
    if target.exists():
        assert json.loads(target.read_bytes())==bank
    else:
        target.write_text(json.dumps(bank,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('site',choices=ARCHIVES)
    args = parser.parse_args()
    torch.set_num_threads(2)
    issue(args.root,args.site)
