"""Study 870. Assess both parallel frozen biological nominations on identical chromosome splits."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_egf_covariance_test as earlier
from scripts import systems_egf_program_transfer as integrated
from scripts import systems_egf_ontology as attention
from scripts import systems_egf_rank_test as old
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare,contenders
from vhcell.systems_comparison import diagnostics

PLAN = '52211d22da93ae266e15b78386408322fa8a0fab971580c72e72e12a7028a871'
PRIOR = '49bb7c3b446cc2e16980eb2796356dd1eee644a554d2529e47151cb7b2742879'
ISSUES = [(869,'program-transfer',integrated),(871,'ontology',attention)]
NEW = [[str(i)+'.'+s for s in module.model.NAMES] for i,_,module in ISSUES]
SINGLES = earlier.SINGLES+NEW[0]+NEW[1]
NOMINEES = [n[0] for n in NEW]
CODE = ('scripts/systems_egf_program_transfer_test.py','tests/test_systems_egf_program_transfer_test.py',*earlier.CODE,*integrated.CODE,*attention.CODE)


def fields():
    names,spec = build_field(SINGLES)
    controls = earlier.CONTROLS+NEW[0][-len(integrated.model.BASE):]
    groups = contenders(SINGLES,spec,len(earlier.SINGLES),controls,NOMINEES)
    for methods in NEW:
        nominee = methods[0]
        g = groups[nominee]
        g['unrestricted'] = np.flatnonzero(np.arange(len(names))!=SINGLES.index(nominee))
        def subset(allowed):
            return np.array([i for i in g['field'] if all(SINGLES[j] in allowed for j in spec[i][:2])])
        g['matched'] = subset(set(methods))
        g['same_sources'] = subset(set(SINGLES) if methods==NEW[0] else set(earlier.SINGLES+methods))
    return names,spec,groups


def passes(rows,level):
    if (len(rows)!=8 or {(r['endpoint'],r['draws']) for r in rows}!=
            {(k,n) for k in old.PANELS for n in old.DRAWS}):
        raise ValueError('Missing endpoint or schedule')
    return all(r['upper_97_5']>=0 if r['endpoint'] in old.SERIES[:2] else
               min(r['gain'],r['lower_'+level],r['omission_min'])>0 for r in rows)


def verified(root,study,slug,issue,pin,axes):
    folder = root/('2026-12-19-systems-egf-'+slug)
    directory = folder/'issued'
    source = inventory(directory,pin,['predictions.npz'])['predictions.npz']
    receipt = json.loads((directory/'issued.json').read_bytes())
    code = issue.stamp()
    if (receipt['study']!=study or receipt['code']!=code or receipt['plan']!=issue.PLAN
            or receipt['prior']!=issue.REFERENCE or receipt['rank']!=issue.old.RANK
            or receipt['key']!='join' or receipt['context']!=issue.old.CONTEXT
            or receipt['normal']!=issue.NORMAL or sorted(receipt['inputs'])!=list('0123')):
        raise ValueError('Changed registration')
    if study==869 and (receipt['go']!=attention.REFERENCE or receipt['array']!=integrated.ARRAY):
        raise ValueError('Changed reference')
    def check(packet):
        for k,v in axes.items():
            np.testing.assert_equal(packet[k],v)
    with np.load(source) as f:
        check(f)
        np.testing.assert_equal(f['series'],old.SERIES)
        np.testing.assert_equal(f['names'],issue.model.NAMES)
        np.testing.assert_equal(f['ids'],np.arange(19301))
        p = f['pred']
    parts,pairs = {},{}
    for k,sign in receipt['inputs'].items():
        parts[k] = issue.restore(folder,k,sign,code)
        check(parts[k])
        note = json.loads((folder/('fold'+k)/'issued.json').read_bytes())
        assert sorted(note['inputs'])==issue.old.parents(int(k))
        for key,d in note['inputs'].items():
            assert pairs.setdefault(key,d)==d
    np.testing.assert_equal(p,earlier.assemble(parts,axes['fold'],len(issue.model.NAMES)))
    assert set(pairs)==set(issue.old.PAIRS)
    for k,d in pairs.items():
        check(issue.restore(folder,k,d,code))
    return p


def assess(dest,*pins):
    if digest(REPO/'docs/repeat_systems_egf_program_transfer_test_plan.md')!=PLAN:
        raise ValueError('Changed assessment protocol')
    code = {k:digest(REPO/k) for k in CODE}
    resources()
    folder = dest.parent/'2026-12-19-systems-egf-covariance'
    pred,fold = earlier.verified(folder,integrated.REFERENCE)
    with np.load(folder/'issued/predictions.npz') as f:
        axes = {k:f[k] for k in ('genes','chromosome','fold')}
    new = [verified(dest.parent,*config,pin,axes) for config,pin in zip(ISSUES,pins,strict=True)]
    y,previous,chrom,split = earlier.shortlist.forecasts(dest.parent)
    np.testing.assert_equal(split,fold)
    np.testing.assert_equal(chrom,axes['chromosome'])
    p = np.concatenate((previous,pred,*new))
    names,spec,groups = fields()
    prior_ids = groups[NOMINEES[0]]['historical']
    folder = dest.parent/'2026-12-19-systems-egf-covariance-test/scores'
    info = folder/'comparisons.json.gz'
    if digest(info)!=PRIOR:
        raise ValueError('Prior changed')
    prior = json.loads(gzip.decompress(info.read_bytes()))
    assert [names[i] for i in prior_ids]==prior['names']
    out = dest/'scores'
    out.mkdir()
    report = dict(study=870,plan=PLAN,code=code,issued=pins,prior=PRIOR,names=names,panels={},
                  groups={m:{k:v.tolist() for k,v in g.items()} for m,g in groups.items()})
    table,summary,metrics = [],[],[]
    for endpoint,cols in old.PANELS.items():
        resources()
        v,n,roster = old.totals(y,p,chrom,cols,spec)
        path = folder/(endpoint+'.npz')
        assert digest(path)==prior['panels'][endpoint]['totals']
        with np.load(path) as old_scores:
            np.testing.assert_equal(old_scores['chromosome'],roster)
            np.testing.assert_equal(old_scores['counts'],n)
            np.testing.assert_array_equal(old_scores['values'],v[:,:,prior_ids])
        path = out/(endpoint+'.npz')
        np.savez_compressed(path,values=v,counts=n,chromosome=roster)
        scores = old.ranking(names,old.points(v,n),'860.zero')
        earlier.verify_points(p,y,cols,spec,scores)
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
            compared = compare(v,n,names,len(SINGLES),groups,draws,637)
            rows = []
            for model,g in groups.items():
                earlier.audit(v,n,names,compared[model],g,draws)
                rows.extend(compared[model])
            panel['runs'][str(draws)] = rows
            for row in rows:
                flat = dict(endpoint=endpoint,**row)
                omissions = flat.pop('omissions')
                summary.append(dict(**flat,omission_min=min(omissions),omission_positive=sum(x>0 for x in omissions)))
                if row['comparison']=='field':
                    print(endpoint,draws,row['model'],row['winner'],row['gain_pct'],flush=True)
        report['panels'][endpoint] = panel
    report['decisions'] = old.decisions(report['panels'])
    report['adjusted'] = {}
    for name in report['decisions']:
        check = [r for r in summary if r['model']+'/'+r['comparison']==name]
        assert passes(check,'97_5')==report['decisions'][name]
        report['adjusted'][name] = passes(check,'98_75')
    for candidate in NOMINEES:
        assert candidate+'/field' in report['adjusted']
    report['metrics'] = old.save_table(out/'metrics.csv',metrics)
    report['points'] = old.save_table(out/'points.csv',table)
    report['summary'] = old.save_table(out/'summary.csv',summary)
    assert {k:digest(REPO/k) for k in CODE}==code
    path = out/'comparisons.json.gz'
    with path.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(report,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print('Saved',digest(path),flush=True)


if __name__=='__main__':
    assess(Path(sys.argv[1]),*sys.argv[2:])
