"""Study 750. Test the distal response estimator on five fixed gene panels."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_cis_dynamics_test as local
from scripts import systems_contact_response as issue
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, contenders

PLAN = '363ce20aae0fc798a99b72572f39f59d5e435d730fba231e11d6f253ab539f5d'
LOCAL = 'def63800f8c993636da0082ef8160144bd6063b5df5970595e6edc24c11d9bd3'
NOMINEE = '749.distal'
NEW = ['749.'+s for s in ['distal','distal_none','distal_degree','distal_shifted','distal_rotated','distal_inclusive','distal_unshared','distal_conventional','distal_net','distal_net_none','distal_net_degree','distal_net_shifted','distal_net_rotated','distal_net_inclusive','distal_net_unshared','distal_neighbors','distal_neighbors_none','distal_neighbors_shifted','distal_ridge','distal_boost','distal_ridge_none','distal_boost_none']]
CONTROLS = local.CONTROLS+[NEW[7],*NEW[15:]]


def field(labels):
    if len(labels)!=155 or labels[102:]!=local.NEW+NEW:
        raise ValueError('Different estimates')
    names,spec = build_field(labels)
    g = contenders(labels,spec,133,CONTROLS,[NOMINEE])[NOMINEE]
    a,b = np.array([s[:2] for s in spec]).T
    ix = g['field']
    for name,start in [('current',102),('contacts',133)]:
        g[name] = ix[(a[ix]>=start)&(b[ix]>=start)]
    return names,spec,g


def repeat(rows):
    return any(r['comparison'] in ('current','contacts','field') and r['gain']>0 for r in rows)


def axes(promoter,distal,available,shifted):
    linked = (distal>0).any(1)
    if (linked&~available).any():
        raise ValueError('Link lacks a measured chromosome')
    return dict(coding=np.ones(len(linked),bool),contact=linked,without=~linked,
                new_link=((distal>0)&(promoter==0)).any(1),shift_eligible=linked&shifted)


def describe(y,p,keep,cols,minutes,endpoint,names):
    for t in (None,*cols):
        loc = cols if t is None else [t]
        obs = y[:,loc][keep]
        for name,value in zip(names,p,strict=True):
            if np.isfinite(obs).any():
                row = local.metrics(obs,value[:,loc][keep])
            else:
                row = dict(observations=0,mae=None,bias=None,mse=None,correlation=None,
                           matched_sign=0,opposite=0,ties=0)
            yield dict(endpoint=endpoint,model=name,minutes='all' if t is None else int(minutes[t]),**row)


def contrasts(v,n,labels,individuals,g,draws):
    rows = compare(v,n,labels,len(individuals),{NOMINEE:g},draws,637)[NOMINEE]
    k = len(individuals)
    single = '749.distal_net'
    standalone = compare(v[:,:,:k],n,individuals,k,{single:{}},draws,637)[single]
    return rows+[r for r in standalone if r['comparison'] in NEW]


def support(root,genes):
    layers = []
    for key,name in [('tf-occupancy','occupancy'),('tf-contacts','contacts')]:
        folder = root/('2026-12-18-systems-'+key)/'issued'
        file = name+'.npz'
        packet = inventory(folder,issue.SOURCE[key],[file])[file]
        with np.load(packet) as f:
            np.testing.assert_equal(genes,f['genes'])
            if key=='tf-occupancy':
                factors = f['factors']
            else:
                np.testing.assert_equal(factors,f['factors'])
                available,shifted = f['mask_paired'],f['mask_shifted_paired']
            layers.append(f['paired'])
    masks = axes(*layers,available,shifted)
    if int(masks['contact'].sum())!=1124:
        raise ValueError('Changed contact roster')
    return masks,available,shifted

def read_predictions(root,pin):
    directory = root/'2026-12-18-systems-contact-response'
    files = inventory(directory/'issued',pin,['predictions.npz'])
    release = json.loads((directory/'issued/issued.json').read_bytes())
    code = issue.stamp()
    if (release['study']!=749 or release['source']!=issue.SOURCE or release['nominee']!='distal'
            or release['plan']!=issue.PLAN or release['code']!=code or release['key']!='join'
            or sorted(release['inputs'])!=list('0123')):
        raise ValueError('Changed predictor')
    pairs = {}
    for key,sign in release['inputs'].items():
        folder = directory/('fold'+key)
        inventory(folder,sign,['predictions.npz'])
        note = json.loads((folder/'issued.json').read_bytes())
        if note['code']!=code or note['key']!=key or sorted(note['inputs'])!=issue.parents(int(key)):
            raise ValueError('Wrong outer predictions')
        for pair,value in note['inputs'].items():
            if pair in pairs and pairs[pair]!=value:
                raise ValueError('Inconsistent inner receipt')
            pairs[pair] = value
    if sorted(pairs)!=list(issue.PAIRS):
        raise ValueError('Missing inner fit')
    for key,value in pairs.items():
        inventory(directory/('fold'+key),value,['predictions.npz'])
    with np.load(files['predictions.npz']) as f:
        np.testing.assert_equal(f['names'],issue.model.NAMES)
        np.testing.assert_equal(['749.'+s for s in f['names']],NEW)
        predictions = f['log2_change']
        metadata = {k:f[k] for k in ('genes','chromosome','fold','series','minutes')}
    if (predictions.shape!=(22,19301,17) or not np.isfinite(predictions).all()
            or tuple(dict.fromkeys(metadata['series']))!=local.SERIES):
        raise ValueError('Unrecognized response roster')
    return metadata,predictions


def assess(dest,pin,prior_pin):
    if digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_contact_response_test_plan.md')!=PLAN:
        raise ValueError('Assessment plan changed')
    root = dest.parent
    meta,forecasts = read_predictions(root,pin)
    keys,proximal = local.read_predictions(root,LOCAL)
    for k,v in meta.items():
        np.testing.assert_equal(keys[k],v)
    previous = root/'2026-12-18-systems-cis-dynamics-test/scores'
    info = local.transit.verified(previous/'comparisons.json.gz',prior_pin)
    if (info['issued']!=LOCAL or info['plan']!=local.PLAN or
            digest(previous/'direct.npz')!=info['direct'] or len(info['panels'])!=32):
        raise ValueError('Changed assessment or incomplete direct controls')
    with np.load(previous/'direct.npz') as f:
        for k,v in meta.items():
            np.testing.assert_equal(f[k],v)
        names = f['names'].tolist()
        direct = f['log2_change']
    if info['names']!=names+local.NEW:
        raise ValueError('Earlier label mismatch')
    individuals = names+local.NEW+NEW
    labels,spec,g = field(individuals)
    resources()
    bank = np.concatenate((direct,proximal,forecasts))
    del direct,proximal,forecasts
    masks,available,shifted = support(root,meta['genes'])
    truth = inventory(root/'2026-12-18-systems-egf-folds/issued',issue.SOURCE['egf-folds'],['assessment.npz'])
    with np.load(truth['assessment.npz']) as f:
        for k,v in meta.items():
            np.testing.assert_equal(f[k],v)
        y = f['log2_change']
    if y.shape!=bank.shape[1:] or int(np.isfinite(y).sum())!=271536:
        raise ValueError('Incomplete measurements')
    out = dest/'scores'
    out.mkdir()
    with (out/'eligibility.npz').open('xb') as f:
        np.savez_compressed(f,genes=meta['genes'],available=available,shifted=shifted,**masks)
    report = dict(study=750,plan=PLAN,issued=pin,sources=issue.SOURCE,seed=637,previous=prior_pin,
                  names=individuals,methods=len(labels),panels={},eligibility=digest(out/'eligibility.npz'))
    table,detail = [],[]
    partition = {s:np.flatnonzero(meta['series']==s) for s in local.SERIES}
    for axis,keep in masks.items():
        for k,series in {**{k:[k] for k in local.SERIES},**local.PAIRED}.items():
            resources()
            endpoint = k+'_'+axis
            cols = [partition[v] for v in series]
            if len(cols)==1:
                detail.extend(describe(y,bank,keep,cols[0],meta['minutes'],endpoint,individuals))
            values,counts,roster = local.sums(y,bank,meta['chromosome'],keep,cols,spec)
            if axis=='coding':
                earlier = info['panels'][endpoint]
                if digest(previous/(endpoint+'.npz'))!=earlier['totals']:
                    raise ValueError('Changed previous losses')
                with np.load(previous/(endpoint+'.npz')) as f:
                    np.testing.assert_equal(f['chromosome'],roster)
                    np.testing.assert_equal(f['series'],series)
                    np.testing.assert_equal(f['counts'],counts)
                    np.testing.assert_equal(f['values'][:,:,:133],values[:,:,:133])
            path = out/(endpoint+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,chromosome=roster,series=series,counts=counts,values=values)
            panel = dict(series=list(series),chromosomes=roster,totals=digest(path),
                         observations=counts.sum(1).tolist(),runs={})
            for draws in (16384,65536):
                rows = contrasts(values,counts,labels,individuals,g,draws)
                panel['runs'][str(draws)] = rows
                for record in rows:
                    row = dict(endpoint=endpoint,**record)
                    omitted = row.pop('omissions')
                    row.update(omission_min=min(omitted),omission_positive=sum(v>0 for v in omitted))
                    table.append(row)
                    if record['model']==NOMINEE and record['comparison'] in (
                            'field','current','749.distal_none','749.distal_degree','749.distal_shifted','749.distal_rotated','zero','747.cis'):
                        print(endpoint,draws,record['comparison'],record['winner'],
                              record['gain_pct'],record['lower_pct_97_5'],record['upper_pct_97_5'],flush=True)
                if not repeat(rows):
                    break
            report['panels'][endpoint] = panel
            print('Saved',endpoint,panel['totals'],flush=True)
    report['decisions'] = local.decisions(report['panels'])
    report['metrics'] = local.csv_table(out/'metrics.csv',detail)
    report['summary'] = local.csv_table(out/'summary.csv',table)
    path = out/'comparisons.json.gz'
    with path.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as f:
        f.write(json.dumps(report,separators=(',',':'),allow_nan=False).encode())
    print('Complete',digest(path),flush=True)


if __name__=='__main__':
    assess(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
