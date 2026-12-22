"""Study 770. Fresh cross-laboratory conditional prediction of two public RNA contrasts."""
import argparse
import gzip
from urllib.request import build_opener, Request

import numpy as np
from scipy.special import logsumexp
import torch

from scripts import systems_oxygen_reader as reader
from scripts import systems_oxygen_roster as roster
from scripts import systems_regional as regional
from scripts import systems_regional_score as scorer
from scripts import systems_serum_split as split
from scripts import systems_serum_test as old
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import inventory, normal_pressure, sha, verify, write


PLAN = 'docs/repeat_systems_oxygen_test_plan.md'
PLAN_PIN = '53dc036ee50d6194b148f52d155ad2b2e3750af83fbcb823d9f0da6b61624b75'
ROOT = BASE/'2026-12-18-systems-oxygen-test'
PRIVATE = BASE/'2026-12-18-systems-oxygen-frozen-data'
SITES = tuple(reader.REPS)
METHODS = old.methods()+regional.EXTRA
ALPHA = .05/(770*771)


def sensitivity(differences, counts, alpha=ALPHA):
    """Lower bound for the minimum of bootstrap ratios over the complete competition."""
    n,m = differences.shape
    if (n<2 or not m or counts.shape!=(n,) or not np.isfinite(differences).all()
            or not np.isfinite(counts).all() or min(counts)<=0 or not 0<alpha<1):
        raise ValueError('Invalid chromosome totals')
    support = (differences/counts[:,None]).min()
    # For each rival k, D is its excess error sum on one uniform chromosome.
    # Jensen's inequality is not needed. Independence of bootstrap draws gives
    # P(mean D < a) <= exp(n*(t*a + log E exp(-tD))) for every positive t.
    sigma = differences.std(0).clip(min=1.e-10)
    limits = np.full(m,-np.inf)
    for factor in (.125,.25,.5,1.,2.,4.,8.,16.):
        t = factor/sigma
        log_moment = logsumexp(-t*differences,axis=0)-np.log(n)
        limits = np.maximum(limits,(np.log(alpha/m)/n-log_moment)/t)
    # A simultaneous statement on the numerators via the union bound. The
    # denominator is an average gene count between the two extremes.
    ratio = limits/np.where(limits>=0,max(counts),min(counts))
    exponential = float(ratio.min())
    return dict(alpha=alpha,rivals=m,support=float(support),exponential=exponential,
                lower=float(max(support,exponential)))


def panels(synthetic):
    return {name.replace('Trento','Barcelona'):(SITES[old.SITES.index(site)],q)
            for name,(site,q) in old.panels(synthetic).items()}


def fake_counts(site,n):
    """Reuse the synthetic count generator with the corresponding number of replicates."""
    return old.fixture.raw(old.SITES[SITES.index(site)],n)


def mock_packets():
    """Encode two permuted atlas-length tables with no real counts."""
    ref = roster.reference()
    specs = reader.specification()
    packets = {}
    for j,site in enumerate(SITES):
        [(url,info)] = specs[site].items()
        ids = ref.stable if site=='Barcelona' else ref.entrez
        keys = {index:k for k,index in ids.items()}
        count = fake_counts(site,len(ref.genes))
        rows = ['\t'.join(info['header'])]
        for i in np.random.default_rng(770+j).permutation(len(ref.genes)):
            if i not in keys:
                continue
            fields = ['omitted']*len(info['header'])
            fields[0] = (keys[i]+'.3,'+ref.genes[i]+',protein_coding'
                         if site=='Barcelona' else keys[i])
            for slot,col in info['slots'].items():
                fields[col] = str(count[i][slot])
            rows.append('\t'.join(fields))
        body = gzip.compress(('\n'.join(rows)+'\n').encode(),mtime=0)
        packets[site] = reader.parse_site(site,{url:body})
    return packets


def fetch(url):
    require(any(url in table for table in reader.specification().values()),'Unexpected source')
    request = Request(url,headers={'Accept-Encoding':'identity','User-Agent':'VirtualCell-study770/1'})
    return build_opener(old.NoRedirect()).open(request,timeout=180)


def enroll(dest, packets, synthetic):
    technical = {site:{k:p[k] for k in roster.FIELDS} for site,p in packets.items()}
    mapping = roster.resolve(technical)
    idx = mapping['common']
    if synthetic:
        chrom = np.asarray(roster.reference().chromosome)[idx]
        take = np.sort(np.concatenate([np.flatnonzero(chrom==s)[:12] for s in np.unique(chrom)]))
    else:
        take = np.arange(len(idx))
    for site in SITES:
        rows = mapping['rows'][site][take]
        raw = packets[site]['values'][rows]
        with (dest/(site+'.npz')).open('xb') as f:
            np.savez_compressed(f,common=idx[take],rows=rows,raw=raw)
    return dict(genes=len(take),coverage=mapping['coverage'],diagnostics=mapping['diagnostics'])


def acquire(lock,synthetic):
    dest = ROOT/'mock' if synthetic else PRIVATE
    require(not dest.exists(),'Packet exists')
    if synthetic:
        packets = mock_packets()
        dest.mkdir()
    else:
        preflight(lock)
        payloads,origins = reader.acquire(ROOT/'lock.json',lock,fetch)
        dest.mkdir(mode=0o700)
        write(dest/'sources.json',origins)
        for site,packet in payloads.items():
            (dest/site).mkdir()
            for url,body in packet.items():
                with (dest/site/url.split('/')[-1]).open('xb') as f:
                    f.write(body)
            saved = {url:(dest/site/url.split('/')[-1]).read_bytes() for url in packet}
            require(reader.authenticate(site,saved)==origins['sites'][site],'Raw receipt changed')
        packets = {site:reader.parse_site(site,payloads[site]) for site in SITES}
    mapping = enroll(dest,packets,synthetic)
    return write(dest/'issued.json',dict(synthetic=synthetic,lock=lock,
                 mapping=mapping,files=inventory(dest)))


def inputs():
    """Pin the same research code and annotations, without any serum assay results."""
    contract = regional.contract()
    baseline = receipt(REPO/'results/systems_serum_test_lock.json',
                       'e9bb334e5d5dc731a938005201c0b1f73e019a8afb2efb3c382c81af146a64f0')
    prior = receipt(REPO/'results/systems_regional_lock.json','16783980c68de0ed31188119f9c24d4716a5cd148a3f9dfc4bbc585ac83833f4')
    for k in ('methods','runtime','families'):
        require(prior[k]==contract[k],'Regional method drift')
    verify(REPO,prior['files'])
    files = set(contract['files']) | set(prior['files']) | {
        PLAN,reader.MAPPING,'results/systems_serum_test_lock.json','results/systems_regional_lock.json',
        'scripts/systems_oxygen_test.py','tests/test_systems_oxygen_test.py'}
    for module in ('design','reader','roster'):
        files.update([f'docs/repeat_systems_oxygen_{module}_plan.md',
                      f'scripts/systems_oxygen_{module}.py',f'tests/test_systems_oxygen_{module}.py'])
    archives = {k:v for k,v in baseline['archives'].items() if 'serum-design/' not in k}
    archives.update(prior['archives'])
    archives[reader.DESIGN] = reader.DESIGN_PIN
    verify(BASE,archives)
    require(sha(REPO/PLAN)==PLAN_PIN and prior['methods']==METHODS,'Different oxygen plan or bank')
    return dict(study=770,sites=list(SITES),protocol=PLAN_PIN,algorithm=prior['plan'],
                files={k:sha(REPO/k) for k in sorted(files)},archives=archives,
                methods=METHODS,families=prior['families'],runtime=contract['runtime'],
                settings={k:list(v) for k,v in panels(False).items()})


def preflight(lock):
    record = reader.preflight(ROOT/'lock.json',lock)
    require(record['study']==770 and record['protocol']==PLAN_PIN
            and record['methods']==METHODS and record['families']==regional.families(METHODS)
            and record['algorithm']==scorer.PLAN and record['runtime']==dict(old.runtime(),torch=str(torch.__version__))
            and record['files'].get('scripts/systems_oxygen_test.py')==sha(REPO/'scripts/systems_oxygen_test.py'),
            'Inconsistent locked procedure')
    verify(ROOT,record['rehearsal'])
    return record


def selected_source(prior,axis):
    """Study 760 already selected the prior blocks on the common gene axis."""
    source = prior['blocks']['source']
    require(len(source)==len(axis),'Mismatched prior axis')
    return source


def forecast(root, name, pin, lock, synthetic):
    site,q = panels(synthetic)[name]
    source = ROOT/'mock' if synthetic else PRIVATE
    axis,raw = old.load_site(source,pin,site,lock,synthetic)
    normal_pressure()
    prior,extended,external = old.features(axis)
    ref = roster.reference()
    np.testing.assert_array_equal(prior['chromosome'],np.asarray(ref.chromosome)[axis])
    chrom = prior['chromosome']
    groups = split.split_axis(chrom)
    folder = root/name
    folder.mkdir()
    original = folder/'earlier'
    original.mkdir()
    # Refit every prior competitor on this acquisition alone. The 765 routine
    # requires the inner predictions alongside these 161 earlier forecasts.
    shape = (len(axis),raw.shape[3])
    forecasts = {}
    old.append(forecasts,{k:np.broadcast_to(v[:,None],shape) for k,v in external.items()},shape)
    for driver, predictors in ((old.baselines,prior),(old.posterior,extended)):
        for mode in driver.MODES:
            values = driver.run_mode(raw,groups,q,predictors,mode,original/mode,normal_pressure)
            old.append(forecasts,values,shape)
            print(name,mode,len(forecasts),flush=True)
    require(list(forecasts)==old.methods(),'Earlier roster mismatch')
    with (original/'forecasts.npz').open('xb') as f:
        np.savez_compressed(f,common=axis,chromosome=chrom,groups=groups,
                            labels=list(forecasts),predictions=np.stack(list(forecasts.values())))
    del forecasts
    attrs = regional.attributes(axis,np.asarray(ref.genes))
    regional.predict(raw,axis,chrom,selected_source(prior,axis),attrs,q,original,folder)
    return write(folder/'issued.json',dict(setting=name,synthetic=synthetic,lock=lock,
                 acquisition=pin,methods=METHODS,files=inventory(folder)))


def check_panel(root,name,pin,lock,synthetic,tag):
    folder = root/name
    info = receipt(folder/'issued.json',tag)
    require(info['setting']==name and info['acquisition']==pin and info['lock']==lock
            and info['synthetic'] is synthetic and info['methods']==METHODS,'Panel mismatch')
    verify(folder,info['files'])
    return folder


def freeze(root,pin,lock,synthetic):
    source = ROOT/'mock' if synthetic else PRIVATE
    acquisition = receipt(source/'issued.json',pin)
    require(acquisition['lock']==lock and acquisition['synthetic'] is synthetic,'Wrong acquisition')
    verify(source,acquisition['files'])
    hashes = {}
    for name in panels(synthetic):
        hashes[name] = sha(root/name/'issued.json')
        check_panel(root,name,pin,lock,synthetic,hashes[name])
    return write(root/'frozen.json',dict(lock=lock,acquisition=pin,
                 synthetic=synthetic,panels=hashes))


def assess(root,frozen,lock,synthetic):
    release = receipt(root/'frozen.json',frozen)
    require(release['lock']==lock and release['synthetic'] is synthetic
            and list(release['panels'])==list(panels(synthetic)),'Incorrect frozen panel')
    pin = release['acquisition']
    source = ROOT/'mock' if synthetic else PRIVATE
    dest = ROOT/('synthetic-score' if synthetic else 'assessment')
    dest.mkdir()
    reports,serial = {},{}
    for name,(site,q) in panels(synthetic).items():
        normal_pressure()
        folder = check_panel(root,name,pin,lock,synthetic,release['panels'][name])
        axis,raw = old.load_site(source,pin,site,lock,synthetic)
        with np.load(folder/'forecasts.npz') as submitted:
            np.testing.assert_array_equal(axis,submitted['common'])
            np.testing.assert_array_equal(submitted['labels'],METHODS)
            chrom = submitted['chromosome']
            groups = submitted['groups']
            np.testing.assert_array_equal(groups,split.split_axis(chrom))
            y,ref = old.answers(raw,groups,q)
            reports[name] = scorer.score(dest/name,submitted['predictions'],y,chrom,
                                         METHODS,regional.families(METHODS),ref)
        hashes = reports[name]['files']
        comparison = receipt(dest/name/'field.json',hashes['field.json'])
        rivals = comparison['groups'][scorer.MODEL]['field']
        require(len(rivals)==44290 and reports[name]['expanded']==44807,'Incomplete field')
        with np.load(dest/name/'losses.npz') as losses:
            totals = losses['sums']
            delta = totals[:,rivals]-totals[:,[METHODS.index(scorer.MODEL)]]
            serial[name] = sensitivity(delta,losses['counts'])
        print(name,reports[name]['schedules'],flush=True)
    first,second = (reports[s+'_primary'] for s in SITES)
    decisions = {k:scorer.passes(first,second,k) for k in first['comparisons']}
    return write(dest/'decisions.json',dict(study=770,protocol=PLAN_PIN,synthetic=synthetic,
                 frozen=frozen,panels={n:sha(dest/n/'summary.json') for n in reports},
                 decisions=decisions,serial=serial))


def rehearse():
    prepared = inputs()
    write(ROOT/'dry.json',prepared)
    pin = acquire(None,True)
    root = ROOT/'synthetic'
    root.mkdir()
    for name in panels(True):
        forecast(root,name,pin,None,True)
    frozen = freeze(root,pin,None,True)
    score = assess(root,frozen,None,True)
    require(inputs()==prepared,'Changed during rehearsal')
    prepared['rehearsal'] = {'mock/issued.json':pin,'synthetic/frozen.json':frozen,
                             'synthetic-score/decisions.json':score}
    return write(ROOT/'lock.json',prepared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['rehearse','preflight','acquire','predict','freeze','score'])
    parser.add_argument('--lock')
    parser.add_argument('--pin')
    parser.add_argument('--panel', choices=list(panels(False)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage=='rehearse':
        return rehearse()
    preflight(args.lock)
    if args.stage=='preflight':
        return args.lock
    root = ROOT/'predictions'
    if args.stage=='acquire':
        pin = acquire(args.lock,False)
        root.mkdir()
        return pin
    if args.stage=='predict':
        return forecast(root,args.panel,args.pin,args.lock,False)
    if args.stage=='freeze':
        return freeze(root,args.pin,args.lock,False)
    return assess(root,args.pin,args.lock,False)


if __name__=='__main__':
    print(main())
