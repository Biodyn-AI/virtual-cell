"""Study 765. Fit each chromosome exclusion once and calibrate on the inner predictions."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
import time
import torch

from scripts import systems_regional_score as scorer
from scripts import systems_serum_test as old
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, verify, write
from vhcell.systems_serum_posterior import EXPERTS

import numpy as np
from scripts import systems_serum_split as split
from vhcell import systems_regional as model
from vhcell.systems_polysomes_context import calibrate, consensus, smooth_location, stack_matrix


def fit_split(raw, groups, held, q, attrs, source):
    learner = model.fit(split.training(raw,groups,held,q), attrs, source)
    test = np.flatnonzero(np.isin(groups,held))
    forecasts = []
    for k in range(raw.shape[3]):
        query = split.query(raw[:,0,:,k],groups,held,q)
        np.testing.assert_array_equal(test,query['indices'])
        forecasts.append(learner(test,query['x'],k))
    return dict(indices=test, **{k:np.stack([f[k] for f in forecasts],axis=1)
                                for k in forecasts[0]})


HOLDS = tuple(k for n in (1,2) for k in combinations(range(4),n))
HISTORY = ('direct_tree','mean_tree','direct_linear','xgb','randomized','two_arm',
           'smooth','rotation','graph_tf','graph_pathway','graph_metabolism')
CANDIDATES = dict(full='regional',core='regional_core',permuted='regional_permuted',
                  no_aux='regional_no_aux')
EXTRA = [*CANDIDATES.values(), 'regional_previous', 'regional_convex',
         *('regional_'+k for k in model.COMPONENTS), 'regional_boost', 'regional_linear',
         'regional_average']
CONTEXT = BASE/'2026-12-18-systems-decay-atlas/issued/context.npz'
ARCH = BASE/'2026-12-18-systems-architecture/issued/architecture.npz'
PINS = {CONTEXT:'b92527a5e95b73ce93c863049c3abb2c9cd7673e95e83d0f59e1de351424adcc',
        ARCH:'83bba13c4c9f09812927dec8c16caecec55d364e305c6e89c1d1b65a71a48a0f'}
PRIOR = '018e271c391a05475500bc126139fad28c54f475192b2ec4d56ac27cb35fdc5c'
MOCK = 'e755326d19a3f48f50b9ceef53d003b8f65f3cca452d5436b771c10fc9c8a894'
PLAN = 'docs/repeat_systems_regional_plan.md'


def combine(raw,groups,outer,q,cache,support):
    """Use exactly three inner validation sets per outer fold to learn all weights."""
    full = cache[outer,]
    test = full['indices']
    train = np.flatnonzero(groups != outer)
    np.testing.assert_array_equal(test,np.flatnonzero(groups == outer))
    r = raw.shape[-1]
    obs = np.full((len(train),r,6),np.nan)
    y = np.full((len(train),r),np.nan)
    buffer = {k:np.full((len(train),r,full[k].shape[-1]),np.nan)
              for k in ('shared',*model.MODES)}

    def pairs(held):
        return np.stack([split.query(raw[:,0,:,i],groups,held,q)['x'] for i in range(r)],axis=1)

    for inner in range(4):
        if inner == outer:
            continue
        held = tuple(sorted((inner,outer)))
        packet = cache[held]
        np.testing.assert_array_equal(packet['indices'],np.flatnonzero(np.isin(groups,held)))
        keep = groups[packet['indices']] == inner
        rows = groups[train] == inner
        validation = split.validation(raw,groups,outer,inner,q)
        np.testing.assert_array_equal(train[rows],validation['indices'])
        y[rows] = validation['y']
        obs[rows] = pairs(held)[keep]
        for k in buffer:
            buffer[k][rows] = packet[k][keep]
    require(all(np.isfinite(a).all() for a in (obs,y,*buffer.values())), 'Missing predictions')
    query = pairs((outer,))
    location = smooth_location(obs)
    info = dict(location=location.tolist())
    output = {}
    for mode,name in [(None,'regional_previous'),*CANDIDATES.items()]:
        def experts(packet):
            return packet['shared'] if mode is None else np.concatenate(
                (packet['shared'],packet[mode]),axis=2)
        x,z = experts(buffer),experts(full)
        beta = calibrate(stack_matrix(x,obs,support[train],location),y)
        output[name] = stack_matrix(z,query,support[test],location) @ beta
        info[name] = beta.tolist()
        if mode == 'full':
            weights = consensus(x,y)
            output['regional_convex'] = z @ weights
            info['regional_convex'] = weights.tolist()
    return output,info


def read_old(root, name, pin, synthetic):
    frozen = receipt(root/'frozen.json',pin)
    require(frozen['synthetic'] is synthetic, 'Wrong prediction bank')
    folder = root/name
    note = receipt(folder/'issued.json',frozen['panels'][name])
    require(note['methods']==old.methods() and note['setting']==name
            and note['acquisition']==frozen['acquisition'] and note['lock']==frozen['lock']
            and note['synthetic'] is synthetic, 'Changed study 760 definitions')
    verify(folder,note['files'])
    return frozen


def attributes(axis, genes):
    for path,pin in PINS.items():
        require(sha(path)==pin,'Altered RNA atlas')
    with np.load(CONTEXT) as c, np.load(ARCH) as a:
        np.testing.assert_equal(a['genes'],genes)
        for k in ('genes','transcript','valid'):
            np.testing.assert_equal(a[k],c[k])
        return (a['features'][axis],c['features'][axis],c['codons'][axis],c['pairs'][axis])


def predict(raw,axis,chrom,source,attrs,q,prior,folder):
    """Accept an authenticated prediction bank, retaining all original labels in order."""
    groups = split.split_axis(chrom)
    with np.load(prior/'forecasts.npz') as bank:
        for key,expected in [('common',axis),('chromosome',chrom),('groups',groups),
                             ('labels',old.methods())]:
            np.testing.assert_array_equal(bank[key],expected)
        forecasts = dict(zip(bank['labels'].tolist(),bank['predictions'],strict=True))
    cache = {}
    for held in HOLDS:
        normal_pressure()
        start = time.monotonic()
        packet = fit_split(raw,groups,held,q,attrs,source)
        key = ''.join(map(str,held))+'.npz'
        with (folder/key).open('xb') as f:
            np.savez_compressed(f,**packet)
        columns = []
        for mode,experts in [('no_estradiol',HISTORY),('posterior',EXPERTS)]:
            with np.load(prior/mode/key) as z:
                np.testing.assert_array_equal(packet['indices'],z['indices'])
                columns.extend(z[k] for k in experts)
        packet['shared'] = np.stack(columns,axis=2)
        cache[held] = packet
        print(folder.name, key, round(time.monotonic()-start,2), flush=True)
    params = {}
    extra = {k:np.full((len(raw),raw.shape[3]),np.nan) for k in EXTRA}
    for outer in range(4):
        values,params[outer] = combine(raw,groups,outer,q,cache,source[:,0])
        entry = cache[outer,]
        for k,v in values.items():
            extra[k][entry['indices']] = v
        for k in ('boost','linear'):
            extra['regional_'+k][entry['indices']] = entry[k]
        for j,k in enumerate(model.COMPONENTS):
            extra['regional_'+k][entry['indices']] = entry['full'][:,:,j]
    extra['regional_average'] = .5*(forecasts['no_estradiol']+forecasts['posterior'])
    old.append(forecasts,extra,(len(raw),raw.shape[-1]))
    write(folder/'coefficients.json',params)
    with (folder/'forecasts.npz').open('xb') as f:
        np.savez_compressed(f,common=axis,chromosome=chrom,groups=groups,
                            labels=list(forecasts),predictions=np.stack(list(forecasts.values())))


def families(labels):
    return dict(earlier=labels[:161],supervised=labels[115:161],new=EXTRA,external=labels[:115])


def contract():
    require(sha(REPO/PLAN)==scorer.PLAN,'Changed protocol')
    files = {PLAN,'tests/test_systems_regional.py','scripts/systems_regional.py'}
    for module in tuple(sys.modules.values()):
        filename = getattr(module,'__file__',None)
        # Torch exposes synthetic modules with relative __file__ paths.
        if (isinstance(filename,str) and filename.endswith('.py') and Path(filename).is_file()
                and Path(filename).resolve().is_relative_to(REPO)):
            files.add(str(Path(filename).resolve().relative_to(REPO)))
    labels = old.methods()+EXTRA
    return dict(study=765,plan=scorer.PLAN,methods=labels,families=families(labels),
                settings={k:list(v) for k,v in old.panels(False).items()},
                runtime=dict(old.runtime(),torch=str(torch.__version__)),prior=PRIOR,mock=MOCK,
                archives={str(p.relative_to(BASE)):h for p,h in PINS.items()},
                files={k:sha(REPO/k) for k in sorted(files)})


def issue(root,name,lock,synthetic):
    site,q = old.panels(synthetic)[name]
    earlier = old.ROOT/('synthetic' if synthetic else 'predictions')
    bank = read_old(earlier,name,MOCK if synthetic else PRIOR,synthetic)
    source = old.ROOT/'mock' if synthetic else old.PRIVATE
    axis,raw = old.load_site(source,bank['acquisition'],site,bank['lock'],synthetic)
    priors = old.old.load_priors(BASE)
    attrs = attributes(axis,priors['genes'])
    dest = root/name
    dest.mkdir()
    predict(raw,axis,priors['chromosome'][axis],priors['blocks']['source'][axis],
            attrs,q,earlier/name,dest)
    return write(dest/'issued.json',dict(setting=name,synthetic=synthetic,lock=lock,
                 acquisition=bank['acquisition'],methods=old.methods()+EXTRA,files=old.inventory(dest)))


def freeze(root,lock,synthetic):
    earlier = old.ROOT/('synthetic' if synthetic else 'predictions')
    prior = receipt(earlier/'frozen.json',MOCK if synthetic else PRIOR)
    panels = {}
    for name in old.panels(synthetic):
        file = root/name/'issued.json'
        panels[name] = sha(file)
        info = receipt(file,panels[name])
        require(info['setting']==name and info['lock']==lock and info['synthetic'] is synthetic
                and info['acquisition']==prior['acquisition'] and info['methods']==old.methods()+EXTRA,
                'Panel mismatch')
        verify(root/name,info['files'])
    return write(root/'frozen.json',dict(lock=lock,acquisition=prior['acquisition'],
                 synthetic=synthetic,panels=panels))


def assess(root,lock,pin,synthetic):
    frozen = receipt(root/'frozen.json',pin)
    require(frozen['synthetic'] is synthetic and frozen['lock']==lock
            and list(frozen['panels'])==list(old.panels(synthetic)), 'Incorrect frozen bank')
    source = old.ROOT/'mock' if synthetic else old.PRIVATE
    prior = receipt((old.ROOT/('synthetic' if synthetic else 'predictions'))/'frozen.json',
                    MOCK if synthetic else PRIOR)
    dest = root.parent/('assessment' if not synthetic else 'synthetic-score')
    dest.mkdir()
    reports = {}
    labels = old.methods()+EXTRA
    for name,(site,q) in old.panels(synthetic).items():
        normal_pressure()
        folder = root/name
        info = receipt(folder/'issued.json',frozen['panels'][name])
        require(info['lock']==lock and info['acquisition']==frozen['acquisition']==prior['acquisition']
                and info['methods']==labels and info['setting']==name
                and info['synthetic'] is synthetic,'Crossed panels')
        verify(folder,info['files'])
        axis,raw = old.load_site(source,prior['acquisition'],site,prior['lock'],synthetic)
        with np.load(folder/'forecasts.npz') as f:
            np.testing.assert_array_equal(f['common'],axis)
            np.testing.assert_array_equal(f['labels'],labels)
            np.testing.assert_array_equal(f['groups'],split.split_axis(f['chromosome']))
            y,ref = old.answers(raw,f['groups'],q)
            reports[name] = scorer.score(dest/name,f['predictions'],y,f['chromosome'],labels,
                                         families(labels),ref)
        print(name,reports[name]['schedules'],flush=True)
    first,second = (reports[s+'_primary'] for s in old.SITES)
    decisions = {k:scorer.passes(first,second,k) for k in first['comparisons']}
    return write(dest/'decisions.json',dict(study=765,synthetic=synthetic,frozen=pin,
                 panels={n:sha(dest/n/'summary.json') for n in reports},decisions=decisions))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('stage', choices=('lock','issue','freeze','assess'))
    cli.add_argument('--synthetic',action='store_true')
    cli.add_argument('--lock')
    cli.add_argument('--name')
    cli.add_argument('--frozen')
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = args.root/('synthetic' if args.synthetic else 'predictions')
    spec = contract()
    if args.stage=='lock':
        print(write(args.root/'lock.json',spec))
    else:
        require(receipt(args.root/'lock.json',args.lock)==spec,'Contract drift')
        if args.stage=='issue':
            dest.mkdir(exist_ok=True)
            print(issue(dest,args.name,args.lock,args.synthetic))
        elif args.stage=='freeze':
            print(freeze(dest,args.lock,args.synthetic))
        else:
            print(assess(dest,args.lock,args.frozen,args.synthetic))
