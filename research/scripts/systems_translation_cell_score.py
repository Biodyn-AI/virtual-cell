"""Study 732. Compare the sequence and pooled-loading cells with both evidence sets."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_rna_filter_score as prev
from scripts import systems_site_cell_score as direct
from scripts import systems_translation_cell_issue as pooled
from scripts import systems_sequence_cell_issue as sequence
from scripts.systems_promoters_issue import digest, inventory, REPO
from vhcell.systems_field import build_field, losses
from vhcell.systems_source_field import compare, contenders

PLAN = '0602966768ffdf11c4af4bb33e22538ea449042c75fd9bd9ab22bdc781d022bf'
SPEC = '7da63d57d5ae8d654ee5b4474c5145e171b9de1bad3c5cb4d6cd59cede6a7ba7'
SOURCES = {'731':sequence,'726':pooled}
NOMINEES = ('731.coupled','726.coupled')


def added():
    ordinary = [m for m in pooled.MODES if m not in ('zero','half_step')]
    return [k+'.'+m for k in SOURCES for m in [*ordinary,*direct.SCALES]]


def contests(labels,spec,kind):
    prior = {'rna':268,'protein':337}[kind]
    if labels[prior:]!=added() or direct.NOMINEE not in labels[:87]:
        raise ValueError('Different cell or field')
    groups = contenders(labels,spec,prior,labels[:87],NOMINEES)
    a,b = np.asarray([s[:2] for s in spec]).T
    for model,z in groups.items():
        z['previous_direct'] = z.pop('controls')
        keep = z['field']
        if model==NOMINEES[0]:
            ok = np.array([i<87 or label.startswith('731.') for i,label in enumerate(labels)])
            z['direct'] = keep[ok[a[keep]]&ok[b[keep]]]
            z['direct_single'] = np.intersect1d(z['direct'],z['single'])
        else:
            ok = np.array([not label.startswith('731.') for label in labels])
            z['original'] = keep[ok[a[keep]]&ok[b[keep]]]
    return groups


def mapping(names,previous):
    index = {name:i for i,name in enumerate(names)}
    if (len(index)!=len(names) or len(set(previous))!=len(previous)
            or not set(previous)<=index.keys()):
        raise ValueError('Ambiguous historical field')
    return np.array([index[k] for k in previous])


def extend(y,p,c,roster,spec,slots,k,reference,counts):
    """Reuse the verified 722 field and recalculate every single as a check."""
    use = np.ones(len(spec),bool)
    use[slots[k:]] = False
    extra,n = losses(y,p,c,roster,[spec[i] for i in np.flatnonzero(use)])
    np.testing.assert_array_equal(n,counts)
    np.testing.assert_array_equal(extra[:,:k],reference[:,:k])
    full = np.empty((len(roster),len(spec)))
    full[:,slots] = reference
    full[:,use] = extra
    return full


def repeat(stats):
    return any(r['gain']>0 and r['comparison'] in ('field','direct','new','original')
               for rows in stats.values() for r in rows)


def verified(path,pin):
    if digest(path)!=pin:
        raise ValueError(f'File changed {path}')
    return json.loads(gzip.decompress(path.read_bytes()))


def read_models(dest,pins,genes,times):
    prediction = {}
    for key,source in SOURCES.items():
        folder = dest.parent/('2026-12-18-systems-'+('sequence-cell' if key=='731' else 'translation-cell'))/'issued'
        files = inventory(folder,pins[key],[m+'.npz' for m in source.MODES])
        record = json.loads((folder/'issued.json').read_bytes())
        if (record['plan']!=source.PLAN or record['study']!=int(key) or record['name']!='coupled'
                or record['reference']!=source.REFERENCE or list(record['modes'])!=list(pooled.MODES)
                or set(record['files'])!=set(files) or record['minutes']!=times):
            raise ValueError('Unregistered forecast')
        for mode in pooled.MODES:
            with np.load(files[mode+'.npz']) as f:
                np.testing.assert_array_equal(f['genes'],genes)
                np.testing.assert_array_equal(f['minutes'],times)
                pair = {k:f[k] for k in ('rna','protein')}
            for kind,z in pair.items():
                if z.shape!=(len(times),len(genes)) or not np.isfinite(z).all() or abs(z[0]).max()>1.e-10:
                    raise ValueError('Invalid cell output')
                if mode=='zero' and abs(z).max()>1.e-10:
                    raise ValueError('Perturbed equilibrium')
                if mode=='half_step' and abs(z-prediction[key+'.coupled'][kind]).max()>=.001:
                    raise ValueError('Unstable integration')
            if mode not in ('zero','half_step'):
                prediction[key+'.'+mode] = pair
        for label,scale in direct.SCALES.items():
            prediction[key+'.'+label] = {k:v*scale for k,v in prediction[key+'.coupled'].items()}
    if list(prediction)!=added():
        raise ValueError('Unexpected mode order')
    return prediction


def evaluate(folder,series,roster,counts,values,labels,names,groups):
    folder.mkdir()
    with (folder/'totals.npz').open('xb') as f:
        np.savez_compressed(f,chromosome=roster,series=series,values=values,counts=counts)
    record = dict(genes_by_chromosome=roster,series=series,seed=prev.SEED,
                  totals=digest(folder/'totals.npz'),runs={})
    for draws in (16384,65536):
        prev.normal_pressure()
        rows = compare(values,counts,names,len(labels),groups,draws,prev.SEED)
        record['runs'][str(draws)] = rows
        for key,z in rows.items():
            for r in z:
                if r['comparison'] in ('field','direct','original','661.coupled','zero','726.coupled'):
                    print(folder.name,key,draws,r['comparison'],r['winner'],r['gain_pct'],
                          r['lower_pct_97_5'],r['upper_pct_97_5'],flush=True)
        if not repeat(rows):
            break
    prev.write_report(folder,record)
    return digest(folder/'comparisons.json.gz')


def extend_panel(directory,tab,observed,genes,original,clock,chrom,masks,old,new,kind,spec,slots,k):
    folder,key = directory,directory.name
    report = verified(folder/'comparisons.json.gz',tab['files'][key])
    axis = key.rsplit('_',1)[-1]
    roster,series = report['genes_by_chromosome'],report['series']
    if digest(folder/'totals.npz')!=report['totals'] or report['seed']!=prev.SEED:
        raise ValueError('Historical loss table changed')
    with np.load(folder/'totals.npz') as f:
        np.testing.assert_array_equal(f['series'],series)
        np.testing.assert_array_equal(f['chromosome'],roster)
        counts,ref = f['counts'],f['values']
    data = []
    for i,program in enumerate(series):
        obs = observed[program]
        y,p,c = prev.panels(obs,genes,original,clock,chrom,old,new,kind,{axis:masks[axis]})[axis]
        stats = dict(assigned=len(c),measured=int(np.isfinite(y).any(1).sum()),
                     observations=int(np.isfinite(y).sum()),minutes=obs[1].tolist())
        if stats!=tab['coverage'][program+'_'+axis]:
            raise ValueError('Changed gene or assay coverage')
        data.append(extend(y,p,c,roster,spec,slots,k,ref[i],counts[i]))
        del p
    return series,roster,counts,np.stack(data)


def score(dest,pins):
    prev.normal_pressure()
    prior = dest.parent/'2026-12-18-systems-rna-filter-test'
    if (digest(REPO/'docs/repeat_systems_translation_cell_test_plan.md')!=PLAN
            or digest(prior/'spec.json')!=SPEC):
        raise ValueError('Plan or model bank changed')
    original_spec = json.loads((prior/'spec.json').read_bytes())
    folders = {k:Path(v) for k,v in original_spec['folders'].items()}
    meta = inventory(folders['622']/'issued',prev.ATLAS,['metadata.npz'])
    with np.load(meta['metadata.npz']) as f:
        genes,chrom = f['genes'],f['chromosome']
        original,clock,store = prev.bank(folders,prev.HISTORICAL)
        masks = prev.partition(genes,original,f)
    old = {k:store[k] for k in prev.benchmarks(store)}
    del store
    extra = read_models(dest,pins,genes,sorted(clock,key=clock.get))
    tab = verified(prior/'scores/comparisons.json.gz',pins['722'])
    assays = {'596':prev.RNA,'597':prev.PROTEIN,'602':prev.LATE}
    if (tab['study']!=722 or tab['plan']!=prev.PLAN or tab['assays']!=assays
            or len(tab['files'])!=44 or len(tab['coverage'])!=36):
        raise ValueError('Different historical assessment')
    observed = {}
    for n,key in assays.items():
        design,hashes = prev.load_design(folders[n],key)
        if n=='597':
            design = {'protein':design}
        for series,entry in design.items():
            observed[series] = prev.assay(folders[n],series,entry,hashes)
    observed['matched_rna'],observed['matched_protein'] = prev.match_at_day(
        observed['GSE282654'],observed['protein'])
    out = dest/'scores'
    record = dict(study=732,plan=PLAN,issued=pins,assays=assays,models={},files={},coverage=tab['coverage'])
    out.mkdir()
    for kind in ('rna','protein'):
        prev.normal_pressure()
        new = prev.materialize(folders,original_spec['pin'],original_spec['new'],genes,clock,kind)
        previous = [*old,*new]
        if previous!=tab['models'][kind]:
            raise ValueError('Earlier roster mismatch')
        new.update(extra)
        labels = [*old,*new]
        record['models'][kind] = labels
        names,spec = build_field(labels)
        groups = contests(labels,spec,kind)
        slots = mapping(names,build_field(previous)[0])
        for key in tab['files']:
            if key.rsplit('_',1)[0].endswith('protein')!=(kind=='protein'):
                continue
            prev.normal_pressure()
            series,roster,counts,v = extend_panel(prior/'scores'/key,tab,observed,genes,
                original,clock,chrom,masks,old,new,kind,spec,slots,len(previous))
            record['files'][key] = evaluate(out/key,series,roster,counts,v,labels,names,groups)
            del v
        del new,names,spec,groups
    if set(record['files'])!=set(tab['files']):
        raise ValueError('Missing panel')
    prev.write_report(out,record)


if __name__=='__main__':
    folder = Path(sys.argv[1]).resolve()
    score(folder,json.loads((folder/'pins.json').read_bytes()))
