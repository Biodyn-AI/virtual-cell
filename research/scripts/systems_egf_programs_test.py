"""Study 857. Evaluate conditional gene responses against the full study 777 field."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_cis_dynamics_test as local
from scripts import systems_response_basis_test as old
from scripts import systems_egf_programs as issue
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, contenders

PLAN = 'ec25d74f293fd45fa02b813d173315353ac4647b48780fc0c0667dc90ab51c89'
PRIOR = '83628c781b93163c28026d9c9a238d776b950d6d36c5ab4458d79618bc6b6389'
CONTEXT = '773487e6f37345fe4f63b22fb2686bcf20b21d17c0e25be4a6b5abc53181ef8c'
NEW = ['856.'+n for n in issue.model.NAMES]
NOMINEE = NEW[0]
CONTROLS = old.CONTROLS+['856.conventional',*NEW[-4:]]


def field(labels):
    if len(labels)!=189 or labels[176:]!=NEW:
        raise ValueError('Different estimates')
    names,spec = build_field(labels)
    groups = contenders(labels,spec,176,CONTROLS,[NOMINEE])[NOMINEE]
    a,b = np.array([s[:2] for s in spec]).T
    ix = groups['field']
    groups['program_only'] = ix[(a[ix]>=176)&(b[ix]>=176)]
    groups['unrestricted'] = np.flatnonzero(np.arange(len(names))!=labels.index(NOMINEE))
    earlier,_,g = old.field(labels[:176])
    if [names[j] for j in groups['historical']]!=earlier:
        raise ValueError('Changed order of earlier estimates')
    groups['earlier_controls'] = groups['historical'][g['controls']]
    return names,spec,groups


def repeat(rows):
    return any(r['model']==NOMINEE and r['comparison'] in ('program_only','field')
               and r['gain']>0 for r in rows)


def extend(y,p,chrom,cols,spec,ids,previous,k):
    """Reuse authenticated mixtures. Recheck every earlier individual on all observations."""
    original,n,roster = previous
    calc = np.ones(len(spec),bool)
    calc[ids[k:]] = False
    observed,counts,labels = local.sums(y,p,chrom,np.ones(len(y),bool),cols,
                                       [spec[j] for j in np.flatnonzero(calc)])
    np.testing.assert_equal(counts,n)
    np.testing.assert_equal(labels,roster)
    np.testing.assert_array_equal(observed[:,:,:k],original[:,:,:k])
    values = np.empty((*n.shape,len(spec)))
    values[:,:,ids] = original
    values[:,:,calc] = observed
    return values,counts,labels


def contrasts(v,n,labels,individuals,g,draws):
    rows = compare(v,n,labels,len(individuals),{NOMINEE:g},draws,637)[NOMINEE]
    k = len(individuals)
    single = '856.regulated'
    standalone = compare(v[:,:,:k],n,individuals,k,{single:{}},draws,637)[single]
    return rows+[r for r in standalone if r['comparison'] in NEW]


def read_predictions(root,pin):
    directory = root/'2026-12-19-systems-egf-programs'
    files = inventory(directory/'issued',pin,['predictions.npz'])
    release = json.loads((directory/'issued/issued.json').read_bytes())
    code = issue.stamp()
    if (release['study']!=856 or release['source']!=issue.earlier.SOURCE or release['nominee']!='programs'
            or release['plan']!=issue.PLAN or release['code']!=code or release['key']!='join'
            or release['context']!=CONTEXT or release['prior']!=issue.PRIOR
            or sorted(release['inputs'])!=list('0123')):
        raise ValueError('Changed predictor')
    with np.load(files['predictions.npz']) as f:
        np.testing.assert_equal(f['names'],issue.model.NAMES)
        predictions = f['log2_change']
        metadata = {k:f[k] for k in (*issue.AXES,'fold')}
    pairs = {}
    parts = []
    for key in issue.OUTER:
        part = issue.restore(directory,key,release['inputs'][key],code,CONTEXT)
        for k in issue.AXES:
            np.testing.assert_equal(part[k],metadata[k])
        parts.append((part['ids'],part['log2_change']))
        note = json.loads((directory/('fold'+key)/'issued.json').read_bytes())
        if sorted(note['inputs'])!=issue.parents(int(key)):
            raise ValueError('Missing inner fit')
        for pair,value in note['inputs'].items():
            if pairs.setdefault(pair,value)!=value:
                raise ValueError('Inconsistent inner receipt')
    np.testing.assert_array_equal(issue.merge(metadata['fold'],parts),predictions)
    for key,pair in pairs.items():
        issue.restore(directory,key,pair,code,CONTEXT)
    return metadata,predictions


def assess(dest,pin):
    if (digest(REPO/'docs/repeat_systems_egf_programs_test_plan.md')!=PLAN
            or digest(dest/'repo/docs/repeat_systems_egf_programs_test_plan.md')!=PLAN):
        raise ValueError('Changed scoring protocol')
    root = dest.parent
    meta,forecasts = read_predictions(root,pin)
    previous = root/'2026-12-18-systems-response-basis-test/scores'
    info = local.transit.verified(previous/'comparisons.json.gz',PRIOR)
    if info['plan']!=old.PLAN or info['issued']!=issue.PRIOR or info['previous']!=old.PRIOR:
        raise ValueError('Historical forecast mismatch')
    keys,basis = old.read_predictions(root,issue.PRIOR)
    contact = local.transit.verified(root/'2026-12-18-systems-contact-response-test/scores/comparisons.json.gz',old.PRIOR)
    before = root/'2026-12-18-systems-cis-dynamics-test/scores'
    source = local.transit.verified(before/'comparisons.json.gz',contact['previous'])
    if source['issued']!=old.distal.LOCAL or digest(before/'direct.npz')!=source['direct']:
        raise ValueError('Changed direct forecasts')
    promoter_meta,promoter = local.read_predictions(root,old.distal.LOCAL)
    axes,contacts = old.distal.read_predictions(root,contact['issued'])
    with np.load(before/'direct.npz') as f:
        for k,v in meta.items():
            for packet in (keys,promoter_meta,axes,f):
                np.testing.assert_equal(packet[k],v)
        direct = f['log2_change']
        individuals = f['names'].tolist()+local.NEW+old.distal.NEW+old.NEW+NEW
    if info['names']!=individuals[:176]:
        raise ValueError('Earlier label mismatch')
    labels,spec,g = field(individuals)
    resources()
    bank = np.concatenate((direct,promoter,contacts,basis,forecasts))
    del direct,promoter,contacts,basis,forecasts
    keep = np.ones(len(meta['genes']),bool)
    truth = inventory(root/'2026-12-18-systems-egf-folds/issued',issue.earlier.SOURCE['egf-folds'],['assessment.npz'])
    with np.load(truth['assessment.npz']) as f:
        for k,v in meta.items():
            np.testing.assert_equal(f[k],v)
        y = f['log2_change']
    if y.shape!=bank.shape[1:] or int(np.isfinite(y).sum())!=271536:
        raise ValueError('Incomplete measurements')
    out = dest/'scores'
    out.mkdir()
    report = dict(study=857,plan=PLAN,issued=pin,sources=issue.earlier.SOURCE,seed=637,previous=PRIOR,
                  names=individuals,methods=len(labels),panels={})
    table,detail = [],[]
    partition = {s:np.flatnonzero(meta['series']==s) for s in local.SERIES}
    for k,series in {**{k:[k] for k in local.SERIES},**local.PAIRED}.items():
        resources()
        endpoint = k+'_coding'
        cols = [partition[v] for v in series]
        if len(cols)==1:
            detail.extend(old.distal.describe(y,bank,keep,cols[0],meta['minutes'],endpoint,individuals))
        earlier = info['panels'][endpoint]
        if digest(previous/(endpoint+'.npz'))!=earlier['totals']:
            raise ValueError('Changed previous losses')
        with np.load(previous/(endpoint+'.npz')) as f:
            np.testing.assert_equal(f['series'],series)
            prior = (f['values'],f['counts'],f['chromosome'].tolist())
        values,counts,roster = extend(y,bank,meta['chromosome'],cols,spec,g['historical'],prior,176)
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
                        'field','unrestricted','historical','controls','856.without_regulated'):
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
    assess(Path(sys.argv[1]).resolve(),sys.argv[2])
