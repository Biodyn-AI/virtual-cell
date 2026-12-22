"""951 post hoc. Fixed comparisons partitioned by peer coverage and receiving lines."""
import json
from pathlib import Path
import numpy as np
from scripts import systems_growth_geometry_score as scorer
from scripts.systems_growth_surface_contrast import contrast, selected, checked
from scripts.systems_growth_recovery_verify import sampling, original, near

OUT = scorer.src.OUT
PIN = '2ec8fa67ce103884dd8d2a3b59832177663294d7e38d8b2dbe12543aaef985f2'
CHECKS = ('anchor','center951','summary951','uncoupled951','reversed951','interactions946',
          'previous_winner','expanded_winner')


def strata(donors,lines):
    return np.where(donors<3,0,np.where(lines==1,1,2))


def decompose(w,difference,coverage):
    return np.stack([w@(difference*(coverage[:,None]==i)) for i in range(3)],axis=1)


def forecast(labels,pred,name):
    if name in labels:
        return pred[:,labels.index(name)]
    parts = [i for i in range(len(name)) if name[i]=='+' and
             name[:i] in labels and name[i+1:] in labels]
    j, = parts
    return (pred[:,labels.index(name[:j])]+pred[:,labels.index(name[j+1:])])*.5


def limits(delta,draws):
    return dict(gain=float(delta),bounds=np.quantile(draws,[.0125,.9875]).tolist())


def breakdown(site,bank,groups,packet,leaders,issued):
    rows,labels,pred = bank
    key = site+'_held.npz'
    with np.load(checked(OUT/'issued'/key,issued['files'][key])) as x:
        np.testing.assert_array_equal(rows.center,x['ids'])
        coverage = strata(x['donors'],rows.groupby('pair').line.transform('nunique').to_numpy())
        features = x['features']
        shift = abs(features[-1,:,2]-features[2,:,2])
        assert (features[:,coverage==0]==0.).all()
    with np.load(original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
        np.testing.assert_array_equal(z['ids'],rows.center)
        y = z['values']
    def error(name):
        return abs(forecast(labels,pred,name)-y)
    exposed = forecast(labels,pred,'geometry951')
    final = abs(exposed-forecast(labels,pred,'uncoupled951'))
    changes = [error(groups[k]['winner'])-abs(exposed-y) for k in CHECKS]
    # The last four directions are descriptive comparisons selected after scoring.
    ff,fg = (error(name) for name in leaders)
    heads = (*CHECKS,'summary_vs_center','nominee_vs_FF_leader','nominee_vs_FG_leader','FF_vs_FG_leader')
    diff = np.column_stack([*changes,changes[1]-changes[2],ff-abs(exposed-y),fg-abs(exposed-y),fg-ff])
    w = 1./rows.groupby('pair').pair.transform('size').to_numpy()/rows.pair.nunique()
    point = decompose(w[None],diff,coverage)[0]
    samples = np.vstack([decompose(draw,diff,coverage) for draw in sampling(rows,'date',32768)])
    ix = [packet['groups'].tolist().index(k)-packet['winners'].shape[1] for k in CHECKS]
    totals = samples.sum(1)
    gap = max(near(totals[:,:len(ix)],packet['fixed_draws'][:,ix]),
              near(point.sum(0)[:len(ix)],[groups[k]['gain'] for k in CHECKS]))
    out = []
    for i,key in enumerate(('sparse','single','multiple')):
        mask = coverage==i
        parts = {k:limits(point[i,j],samples[:,i,j]) for j,k in enumerate(heads)}
        out.append(dict(status=key,wells=int(mask.sum()),mass=float(w[mask].sum()),groups=parts,
                        middle_change=float(np.median(shift[mask])) if mask.any() else None,
                        final_change=float(np.median(final[mask])) if mask.any() else None))
    total = {k:limits(point[:,j].sum(),totals[:,j]) for j,k in enumerate(heads)}
    return dict(contributions=out,draws=len(samples),max_gap=gap,total=total)


def run():
    report = json.loads(checked(OUT/'scores/summary.json',PIN).read_text())
    issued = json.loads(checked(OUT/'issued/issued.json',report['issued']).read_text())
    assert __debug__ and report['study']==951 and issued['study']==951
    banks = scorer.load(report['issued'])
    leaders = [report['panels'][s+'_date']['groups']['all']['winner'] for s in ('FF','FG')]
    panels,sites = {},{}
    for file,h in report['files'].items():
        key = file[:-4]
        groups = report['panels'][key]['groups']
        with np.load(checked(OUT/'scores'/file,h)) as z:
            p = dict(z)
        panels[key] = dict(neural=contrast(p,'visible951','hidden951'),
                           tree=contrast(p,'tree951','tree_center951'),
                           summary=contrast(p,'summary951','center951'),leaders=selected(p,groups))
        if key.endswith('_date'):
            site = key[:2]
            sites[site] = breakdown(site,banks[site],groups,p,leaders,issued)
            print(site,sites[site]['max_gap'],flush=True)
    with (OUT/'contrasts.json').open('x') as out:
        json.dump(dict(study=951,post_hoc=True,scores=PIN,panels=panels,sites=sites,
                       leaders=leaders),out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    run()
