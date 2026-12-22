"""Study 868. Compare masked gene models, then replay all draw and omission decisions."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_egf_rank_test as old
from scripts import systems_egf_covariance as issue
from scripts import systems_egf_transfer_ranks as transfer
from scripts import systems_egf_shortlist as shortlist
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, contenders
from vhcell.systems_comparison import diagnostics

PLAN = 'f725aa6add288d6f3d1a0e4205488ea86d97fdb8db58bdfb5112ee7d88032a6e'
NEW = ['867.'+s for s in issue.model.NAMES]
SINGLES = transfer.NAMES+NEW
NOMINEE = NEW[0]
CONTROLS = transfer.CONTROLS+NEW[-len(issue.model.BASE):]
CODE = ('scripts/systems_egf_covariance_test.py','tests/test_systems_egf_covariance_test.py',
        'scripts/systems_egf_shortlist.py','scripts/systems_egf_transfer_ranks.py',*old.stamp().keys())


def field(singles,nominee,controls,prior):
    names,spec = build_field(singles)
    g = contenders(singles,spec,prior,controls,[nominee])[nominee]
    g['unrestricted'] = np.flatnonzero(np.arange(len(names))!=singles.index(nominee))
    return names,spec,g


def assemble(parts,fold,size):
    assert set(parts)==set('0123')
    out = np.full((size,len(fold),3),np.nan)
    for k,item in parts.items():
        np.testing.assert_equal(item['ids'],np.flatnonzero(fold==int(k)))
        np.testing.assert_equal(item['pred'].shape,(size,len(item['ids']),3))
        out[:,item['ids']] = item['pred']
    if not np.isfinite(out).all():
        raise ValueError('Missing predictions')
    return out


def verified(folder,pin):
    directory = folder/'issued'
    source = inventory(directory,pin,['predictions.npz'])['predictions.npz']
    receipt = json.loads((directory/'issued.json').read_bytes())
    code = issue.stamp()
    if (receipt['study']!=867 or receipt['code']!=code or receipt['plan']!=issue.PLAN
            or receipt['prior']!=issue.REFERENCE or receipt['rank']!=issue.old.RANK
            or receipt['key']!='join' or receipt['context']!=issue.old.CONTEXT
            or receipt['normal']!=issue.NORMAL or sorted(receipt['inputs'])!=list('0123')):
        raise ValueError('Changed registration')
    with np.load(source) as f:
        np.testing.assert_equal(f['series'],old.SERIES)
        np.testing.assert_equal(f['names'],issue.model.NAMES)
        np.testing.assert_equal(f['ids'],np.arange(19301))
        p,fold = f['pred'],f['fold']
    parts,pairs = {},{}
    for k,sign in receipt['inputs'].items():
        parts[k] = issue.restore(folder,k,sign,code)
        note = json.loads((folder/('fold'+k)/'issued.json').read_bytes())
        assert sorted(note['inputs'])==issue.old.parents(int(k))
        for key,d in note['inputs'].items():
            assert pairs.setdefault(key,d)==d
    np.testing.assert_equal(p,assemble(parts,fold,len(NEW)))
    assert set(pairs)==set(issue.old.PAIRS)
    for k,d in pairs.items():
        child = issue.restore(folder,k,d,code)
        np.testing.assert_equal(fold,child['fold'])
    return p,fold


def audit(v,n,names,rows,groups,draws):
    """Independent exhaustive matrix replay in draw blocks, with no dominance pruning."""
    width = n.shape[1]
    sampled = np.random.default_rng(637).integers(width,size=(draws,width))
    w = np.vstack([np.ones(width),1-np.eye(width),*(np.bincount(r,minlength=width) for r in sampled)])
    indices = {k:names.index(k) for r in rows for k in (r['winner'],r['model'])}
    ledger = {k:np.empty(len(w)) for k in (*indices,*groups)}
    for start in range(0,len(w),512):
        sl = slice(start,start+512)
        weights = w[sl]
        table = sum((weights@a)/(weights@b)[:,None] for a,b in zip(v,n,strict=True))/len(n)
        for k,j in indices.items():
            ledger[k][sl] = table[:,j]
        for k,ids in groups.items():
            ledger[k][sl] = table[:,ids].min(1)
    def near(a,b):
        np.testing.assert_allclose(a,b,rtol=0,atol=2.e-10)
    q = [.025,.975,.0125,.9875,.00625,.99375]
    for r in rows:
        lhs = ledger[r['model']]
        rhs = ledger[r['comparison']]
        near(r['loss'],lhs[0])
        near(r['rival_loss'],rhs[0])
        near(ledger[r['winner']][0],rhs[0])
        gain = rhs-lhs
        near(r['gain'],gain[0])
        near(r['omissions'],gain[1:-draws])
        for prefix,values in [('',gain),('_pct',100*gain/rhs)]:
            near(r['gain'+prefix],values[0])
            endpoints = [r[side+prefix+'_'+level] for level in ('95','97_5','98_75')
                         for side in ('lower','upper')]
            near(endpoints,np.quantile(values[-draws:],q))


def verify_points(p,y,cols,spec,scores):
    """Compute each study's loss directly on the original gene order."""
    for (a,b,w),record in zip(spec,scores,strict=True):
        mae = np.mean([np.nanmean(np.abs(y[:,j]-w*p[a,:,j]-(1-w)*p[b,:,j])) for j in cols])
        if abs(record['mae']-mae)>1.e-12:
            raise ValueError('Direct MAE discrepancy')


def assess(dest,pin):
    if digest(REPO/'docs/repeat_systems_egf_covariance_test_plan.md')!=PLAN:
        raise ValueError('Changed assessment protocol')
    code = {k:digest(REPO/k) for k in CODE}
    resources()
    pred,fold = verified(dest.parent/'2026-12-19-systems-egf-covariance',pin)
    y,previous,chrom,split = shortlist.forecasts(dest.parent)
    np.testing.assert_equal(split,fold)
    p = np.concatenate((previous,pred))
    names,spec,g = field(SINGLES,NOMINEE,CONTROLS,len(transfer.NAMES))
    earlier = dest.parent/'2026-12-19-systems-egf-transfer-ranks'
    prior = json.loads(gzip.decompress((earlier/'comparisons.json.gz').read_bytes()))
    assert [names[i] for i in g['historical']]==transfer.field()[0]
    out = dest/'scores'
    out.mkdir()
    report = dict(study=868,plan=PLAN,code=code,issued=pin,prior=shortlist.TRANSFER,
                  names=names,panels={},groups={k:v.tolist() for k,v in g.items()})
    table,summary,metrics = [],[],[]
    for endpoint,cols in old.PANELS.items():
        resources()
        v,n,roster = old.totals(y,p,chrom,cols,spec)
        path = earlier/(endpoint+'.npz')
        assert digest(path)==prior['panels'][endpoint]['totals']
        with np.load(path) as old_scores:
            np.testing.assert_equal(old_scores['chromosome'],roster)
            np.testing.assert_equal(old_scores['counts'],n)
            np.testing.assert_array_equal(old_scores['values'],v[:,:,g['historical']])
        path = out/(endpoint+'.npz')
        np.savez_compressed(path,values=v,counts=n,chromosome=roster)
        scores = old.ranking(names,old.points(v,n),'860.zero')
        verify_points(p,y,cols,spec,scores)
        table.extend(dict(endpoint=endpoint,**r) for r in scores)
        panel = dict(series=[old.SERIES[j] for j in cols],observations=n.sum(1).tolist(),chromosomes=roster,
                     totals=digest(path),scores=scores,runs={})
        if len(cols)==1:
            j = cols[0]
            for label,estimate in zip(SINGLES,p[:,:,j],strict=True):
                sign = np.sign(y[:,j])*np.sign(estimate)
                metrics.append(dict(series=endpoint,model=label,**diagnostics(y[:,j],estimate),
                                    matched_sign=int((sign>0).sum()),opposite=int((sign<0).sum()),
                                    ties=int((sign==0).sum())))
        for draws in old.DRAWS:
            groups = {NOMINEE:g,'867.quantiles':{}}
            compared = compare(v,n,names,len(SINGLES),groups,draws,637)
            rows = compared[NOMINEE]+[r for r in compared['867.quantiles'] if r['comparison'] in NEW]
            audit(v,n,names,rows,g,draws)
            panel['runs'][str(draws)] = rows
            for row in rows:
                flat = dict(endpoint=endpoint,**row)
                omissions = flat.pop('omissions')
                summary.append(dict(**flat,omission_min=min(omissions),omission_positive=sum(x>0 for x in omissions)))
                if row['model']==NOMINEE and row['comparison'] in ('historical','controls','field','unrestricted'):
                    print(endpoint,draws,row['comparison'],row['winner'],row['gain_pct'],flush=True)
        report['panels'][endpoint] = panel
    report['decisions'] = old.decisions(report['panels'])
    for name in report['decisions']:
        check = [r for r in summary if r['model']+'/'+r['comparison']==name]
        assert len(check)==8
        good = all(r['upper_97_5']>=0 if r['endpoint'] in old.SERIES[:2] else
                   min(r['gain'],r['lower_97_5'],r['omission_min'])>0 for r in check)
        assert good==report['decisions'][name]
    report['metrics'] = old.save_table(out/'metrics.csv',metrics)
    report['points'] = old.save_table(out/'points.csv',table)
    report['summary'] = old.save_table(out/'summary.csv',summary)
    assert {k:digest(REPO/k) for k in CODE}==code
    path = out/'comparisons.json.gz'
    with path.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(report,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print('Saved',digest(path),flush=True)


if __name__=='__main__':
    assess(Path(sys.argv[1]),sys.argv[2])
