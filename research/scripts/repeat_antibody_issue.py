"""Generate and independently reproduce the family 212 nomination for each specimen."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts import panel_antibody_predictor as cli
from scripts import repeat_population_issue as earlier
from scripts.repeat_acquisition_packets import SITES
from scripts.repeat_acquisition_score import check_names
from scripts.repeat_reserve_packets import check_design


def issue(root,site):
    if (root/'outcomes').exists() or (root/'authorized.json').exists():
        raise ValueError('Already released')
    check_design(root)
    paths,_ = earlier.roster(root,site)
    base = root/(site+'_initial.json')
    target = root/(site+'_bank.json')
    if not base.exists():
        record = json.loads(target.read_bytes())
        if len(record['methods'])!=65 or sorted(record['entries'])!=[p.stem for p in paths]:
            raise ValueError('Incomplete historical predictions')
        target.rename(base)
    original = json.loads(base.read_bytes())
    spec = json.loads(cli.SPEC.read_bytes())
    old_nets = cli.checked(root/'five',spec['sources']['210'])
    nets = cli.checked(root,spec)
    prior = json.loads(cli.prior.SPEC.read_bytes())
    previous = cli.population.models(root,5,prior['hashes'])
    updated = cli.population.models(root,7,prior['hashes'])
    shared = json.loads(cli.packet.SPEC.read_bytes())
    learned = earlier.consensus.models(root/'training','none',shared['hashes'])
    adaptive = json.loads(Path('results/repeat_panel_weight_check.json').read_bytes())
    historical = json.loads(earlier.WEIGHTS.read_bytes())
    depth = json.loads(Path('results/repeat_surface_depth_coefficients.json').read_bytes())
    pairs = json.loads(Path('results/repeat_panel_pair_coefficients.json').read_bytes())
    earlier.issue_depth(root,root/'depth',depth,site)
    bank = dict(nominee='antibody',entries={},cli={})
    (root/'final').mkdir(exist_ok=True)
    for path in paths:
        old = earlier.assemble(root,path,original,shared['weights'],learned,adaptive,historical)
        field = dict(zip(old['names'],old.pop('cdf'),strict=True))
        sample = cli.packet.read_packet(path)
        five,_ = cli.population.additional(previous,sample)
        seven,errors = cli.population.additional(updated,sample)
        previous_bank = earlier.extend(field,sample,five,seven,errors,prior['weights']['deploy'])
        full = cli.extend(previous_bank,sample,spec['deploy'],old_nets=old_nets,nets=nets)
        if len(full)!=138 or list(full)!=bank.setdefault('methods',list(full)):
            raise ValueError('Registered forecast set changed')
        check_names(bank['methods'],pairs)
        arrays = np.stack(list(full.values()))
        bank['entries'][path.stem] = sha256(arrays.tobytes()).hexdigest()
        dest = root/'final'/path.name
        if not dest.exists():
            temporary = dest.with_suffix('.partial')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,ids=old['ids'],source=old['source'],names=list(full),cdf=arrays)
            temporary.replace(dest)
        del arrays,full,field,old,previous_bank
        _,stored = earlier.load_forecast(root,path,bank)
        deployed = cli.predict(root,path,cached_kumo=root/'public/kumo'/path.name)
        np.testing.assert_array_equal(deployed['cdf'],stored[-1])
        bank['cli'][path.stem] = sha256(deployed['cdf'].tobytes()).hexdigest()
        del stored
        print('matched',path.stem,flush=True)
    if target.exists() and json.loads(target.read_bytes())!=bank:
        raise ValueError('Conflict with saved predictions')
    if not target.exists():
        target.write_text(json.dumps(bank,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('site',choices=SITES)
    args = parser.parse_args()
    torch.set_num_threads(2)
    issue(args.root,args.site)
