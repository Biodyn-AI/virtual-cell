"""Study 777. Score the continuous-time basis against the full earlier EGF field."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_cis_dynamics_test as local
from scripts import systems_contact_response_test as distal
from scripts import systems_response_basis as issue
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, contenders

PLAN = '69164239a83a4ee0e365a08aecf67f3e504db4104b09e945181e187b61b0cd93'
PRIOR = '47ba9ab13c94e61de85ffc123c25203f50ad38002aa9e34628ad63e48a48789d'
NOMINEE = '776.basis'
NEW = ['776.'+n for n in issue.model.NAMES]
CONTROLS = distal.CONTROLS+['776.basis_conventional',*NEW[-3:]]


def field(labels):
    if len(labels)!=176 or labels[102:]!=local.NEW+distal.NEW+NEW:
        raise ValueError('Different estimates')
    names,spec = build_field(labels)
    groups = contenders(labels,spec,155,CONTROLS,[NOMINEE])[NOMINEE]
    a,b = np.array([s[:2] for s in spec]).T
    ix = groups['field']
    for name,start in [('current',102),('profiles',155)]:
        groups[name] = ix[(a[ix]>=start)&(b[ix]>=start)]
    groups['unrestricted'] = np.flatnonzero(np.arange(len(names))!=labels.index(NOMINEE))
    if [names[j] for j in groups['historical']]!=distal.field(labels[:155])[0]:
        raise ValueError('Changed order of earlier estimates')
    return names,spec,groups


def repeat(rows):
    return any(r['model']==NOMINEE and r['comparison'] in ('current','profiles','field')
               and r['gain']>0 for r in rows)


def match_previous(earlier,values,indices):
    """The newer roster interleaves old and new pairs. Use the verified old ordering."""
    np.testing.assert_array_equal(earlier,values[:,:,indices])


def contrasts(v,n,labels,individuals,g,draws):
    rows = compare(v,n,labels,len(individuals),{NOMINEE:g},draws,637)[NOMINEE]
    k = len(individuals)
    single = '776.basis_net'
    standalone = compare(v[:,:,:k],n,individuals,k,{single:{}},draws,637)[single]
    return rows+[r for r in standalone if r['comparison'] in NEW]


def read_predictions(root,pin):
    directory = root/'2026-12-18-systems-response-basis'
    files = inventory(directory/'issued',pin,['predictions.npz'])
    release = json.loads((directory/'issued/issued.json').read_bytes())
    code = issue.stamp()
    if (release['study']!=776 or release['source']!=issue.SOURCE or release['nominee']!='basis'
            or release['plan']!=issue.PLAN or release['code']!=code or release['key']!='join'
            or sorted(release['inputs'])!=list('0123')):
        raise ValueError('Changed predictor')
    pairs = {}
    for key,sign in release['inputs'].items():
        folder = directory/('fold'+key)
        inventory(folder,sign,['predictions.npz'])
        note = json.loads((folder/'issued.json').read_bytes())
        if note['prior_fold']!=issue.PRIOR[key] or note['source']!=issue.SOURCE:
            raise ValueError('Changed earlier estimates')
        if note['code']!=code or note['key']!=key or sorted(note['inputs'])!=issue.parents(int(key)):
            raise ValueError('Wrong outer predictions')
        for pair,value in note['inputs'].items():
            if pair in pairs and pairs[pair]!=value:
                raise ValueError('Inconsistent inner receipt')
            pairs[pair] = value
    if sorted(pairs)!=list(issue.PAIRS):
        raise ValueError('Missing inner fit')
    for key,value in pairs.items():
        folder = directory/('fold'+key)
        inventory(folder,value,['predictions.npz'])
        note = json.loads((folder/'issued.json').read_bytes())
        if (note['source']!=issue.SOURCE or note['prior_fold']!=issue.PRIOR[key]
                or note['code']!=code or note['key']!=key or note['inputs']):
            raise ValueError('Wrong inner predictions')
    with np.load(files['predictions.npz']) as f:
        np.testing.assert_equal(f['names'],issue.model.NAMES)
        np.testing.assert_equal(['776.'+s for s in f['names']],NEW)
        predictions = f['log2_change']
        metadata = {k:f[k] for k in ('genes','chromosome','fold','series','minutes')}
    if (predictions.shape!=(21,19301,17) or not np.isfinite(predictions).all()
            or tuple(dict.fromkeys(metadata['series']))!=local.SERIES):
        raise ValueError('Unrecognized response roster')
    return metadata,predictions


def assess(dest,pin,prior_pin):
    if (digest(dest/'plan.md')!=PLAN or prior_pin!=PRIOR
            or digest(REPO/'docs/repeat_systems_response_basis_test_plan.md')!=PLAN):
        raise ValueError('Assessment plan or previous release changed')
    root = dest.parent
    meta,forecasts = read_predictions(root,pin)
    previous = root/'2026-12-18-systems-contact-response-test/scores'
    info = local.transit.verified(previous/'comparisons.json.gz',PRIOR)
    if info['plan']!=distal.PLAN or len(info['panels'])!=40:
        raise ValueError('Incomplete contact assessment')
    before = root/'2026-12-18-systems-cis-dynamics-test/scores'
    source = local.transit.verified(before/'comparisons.json.gz',info['previous'])
    if source['issued']!=distal.LOCAL or digest(before/'direct.npz')!=source['direct']:
        raise ValueError('Changed direct forecasts')
    keys,promoter = local.read_predictions(root,distal.LOCAL)
    axes,contacts = distal.read_predictions(root,info['issued'])
    with np.load(before/'direct.npz') as f:
        for k,v in meta.items():
            for packet in (keys,axes,f):
                np.testing.assert_equal(packet[k],v)
        direct = f['log2_change']
        individuals = f['names'].tolist()+local.NEW+distal.NEW+NEW
    if info['names']!=individuals[:155]:
        raise ValueError('Earlier label mismatch')
    labels,spec,g = field(individuals)
    resources()
    bank = np.concatenate((direct,promoter,contacts,forecasts))
    del direct,promoter,contacts,forecasts
    keep = np.ones(len(meta['genes']),bool)
    truth = inventory(root/'2026-12-18-systems-egf-folds/issued',issue.SOURCE['egf-folds'],['assessment.npz'])
    with np.load(truth['assessment.npz']) as f:
        for k,v in meta.items():
            np.testing.assert_equal(f[k],v)
        y = f['log2_change']
    if y.shape!=bank.shape[1:] or int(np.isfinite(y).sum())!=271536:
        raise ValueError('Incomplete measurements')
    out = dest/'scores'
    out.mkdir()
    report = dict(study=777,plan=PLAN,issued=pin,sources=issue.SOURCE,seed=637,previous=prior_pin,
                  names=individuals,methods=len(labels),panels={})
    table,detail = [],[]
    partition = {s:np.flatnonzero(meta['series']==s) for s in local.SERIES}
    for k,series in {**{k:[k] for k in local.SERIES},**local.PAIRED}.items():
        resources()
        endpoint = k+'_coding'
        cols = [partition[v] for v in series]
        if len(cols)==1:
            detail.extend(distal.describe(y,bank,keep,cols[0],meta['minutes'],endpoint,individuals))
        values,counts,roster = local.sums(y,bank,meta['chromosome'],keep,cols,spec)
        earlier = info['panels'][endpoint]
        if digest(previous/(endpoint+'.npz'))!=earlier['totals']:
            raise ValueError('Changed previous losses')
        with np.load(previous/(endpoint+'.npz')) as f:
            np.testing.assert_equal(f['chromosome'],roster)
            np.testing.assert_equal(f['series'],series)
            np.testing.assert_equal(f['counts'],counts)
            match_previous(f['values'],values,g['historical'])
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
                        'field','current','historical','controls','776.stack_no_atlas',
                        '776.stack_direct','776.stack_no_regions','zero','747.cis'):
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
