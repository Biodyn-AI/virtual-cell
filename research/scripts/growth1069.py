"""Numerical impossibility certificates for fixed convex growth mixtures."""
import json
from pathlib import Path
import numpy as np
from scripts import growth1039 as archive
from scripts import systems_growth_recovery_score as old

base = archive.base
ROOT = archive.ROOT
OUT = ROOT/'2026-12-21-growth-1069'
PINS = {
    '1039_verification':'666b896e7b27a70a16e0a3b2934d721ddb55bcdcfaa38ff5ce3dcb3f7a67efa1',
    '1057_verification':'61c4aa1907b6cc6bc712e9a39f14eb775d40189caa0b1f2e523e04e620be457c',
    '1063_verification':'288343b97dc44e161a865868d4b42ee6703353bbb1bca908285a9e6c63952b3b',
}
NAMES = ['flags','values','odd','neutral','twice','uniform','nonlinear','attenuate','tangent']
TOL = 1.e-8


def bracket(groups,w,steps):
    """Bound the minimum of each weighted L1 problem with explicit witnesses."""
    assert (w>=0).all() and np.isfinite(w).all()
    x = np.column_stack(groups)
    widths = [v.shape[1] for v in groups]
    offsets = np.cumsum([0]+widths[:-1])
    n = len(w)
    # Rows unable to change sign contribute a fixed linear term on all simplices.
    lo = sum(a.min(1) for a in groups)
    hi = sum(a.max(1) for a in groups)
    active = (lo<0)&(hi>0)
    signs = np.broadcast_to(np.where(lo>=0,127,-127).astype(np.int8),w.shape).copy()
    fixed = (w[:,~active]*(signs[:,~active]/127.))@x[~active]
    varying = x[active]
    weight = w[:,active]
    alpha = np.tile(np.repeat(1./np.array(widths),widths),(n,1))
    best_alpha = alpha.copy()
    best_sign = signs[:,active]
    average = np.zeros_like(weight)
    dual = np.zeros_like(alpha)
    floor,ceil = np.full(n,-np.inf),np.full(n,np.inf)
    rows = np.arange(n)
    for k in range(steps):
        # A shrinking Huber scale avoids jumping between opposite signs at a kink.
        residual = alpha@varying.T
        direction = np.clip(residual*np.sqrt(k+1.),-1.,1.)
        grad = fixed+(direction*weight)@varying
        # A convex average of dual witnesses can balance the subgradients
        # of rows with zero optimal error. It remains in the unit box.
        step = 2./(k+2.)
        average += step*(direction-average)
        dual += step*(grad-dual)
        # The linear minimum separates over the three simplices.
        vertex = np.column_stack([a+grad[:,a:a+b].argmin(1)
                                  for a,b in zip(offsets,widths,strict=True)])
        lower = grad[rows[:,None],vertex].sum(1)
        upper = (alpha*fixed).sum(1)+(np.abs(residual)*weight).sum(1)
        better = lower>floor
        best_sign[better] = np.rint(127.*direction[better])
        best_alpha[upper<ceil] = alpha[upper<ceil]
        floor = np.maximum(lower,floor)
        averaged = sum(dual[:,a:a+b].min(1) for a,b in zip(offsets,widths,strict=True))
        better = averaged>floor
        best_sign[better] = np.rint(127.*average[better])
        floor = np.maximum(averaged,floor)
        ceil = np.minimum(upper,ceil)
        if np.max(ceil-floor)<1.e-8:
            break
        # A conditional gradient step stays feasible. Convergence is not needed
        # for validity, as even one witness proves the inequality.
        alpha *= 1.-step
        alpha[rows[:,None],vertex] += step
    assert np.all(floor<=ceil+TOL)
    signs[:,active] = best_sign
    # Certify against the actual stored, quantized witness.
    checked = fixed+((best_sign/127.)*weight)@varying
    floor = sum(checked[:,a:a+b].min(1) for a,b in zip(offsets,widths,strict=True))
    return floor,ceil,signs,best_alpha


def receipt(number,kind):
    pin = Path('results/growth'+number+'_verification.json')
    assert base.digest(pin)==PINS[number+'_verification']
    src = Path('results/growth'+number+'_'+kind+'.json')
    assert base.digest(src)==json.loads(pin.read_text())[kind]
    return json.loads(src.read_text())


def packet(site,number,rows):
    name = site+'.npz'
    root = ROOT/('2026-12-21-growth-'+number)
    file = (root if number=='1063' else root/'issued')/name
    assert base.digest(file)==receipt(number,'issued')['files'][name]
    with np.load(file) as z:
        np.testing.assert_array_equal(rows.center,z['ids'])
        p = dict(zip(z['names'],z['values'].T,strict=True))
        if number=='1063':
            p.update(zip(['uniform1057','unshrunk1052','start1046'],z['history'].T,strict=True))
            p['signal'] = z['signal']
    return p


def features(site,r):
    a,b,c = (packet(site,i,r) for i in ('1039','1057','1063'))
    with archive.archived('coverage',site+'.npz') as f:
        np.testing.assert_array_equal(f['ids'],r.center)
        starts = f['values'][:,[f['names'].tolist().index(k+'979')
                               for k in ('low','linear','uncorrected')]]
    full = b['uniform1057']-b['plain1057']
    calibration = np.column_stack([np.zeros(len(r)),a['timeless1039']-a['anchor1039'],
                                   a['no_plate1039']-a['anchor1039']])
    increments = np.column_stack([np.zeros(len(r)),full]+[
        c[k+'1063']-c['start1046'] for k in NAMES])
    checks = [(starts.mean(1),b['plain1057']),
              (full,c['unshrunk1052']-c['start1046']),
              (starts.mean(1)+increments[:,-1],c['common1063'])]
    for left,right in checks:
        np.testing.assert_allclose(left,right,atol=1.e-10,rtol=0.)
    return starts,calibration,increments,c['tangent1063']


def describe(g,nd):
    limits = old.stats(g[nd:])
    omitted = int((g[1:nd]<=0.).sum())
    return dict(point=g[0],worst_omission=g[1:nd].min(),impossible_omissions=omitted,
                nonpositive_draws=int((g[nd:]<=0.).sum()),endpoints=limits,
                excluded=bool(omitted or limits['0.975'][0]<=0.))


def evaluate(key,r,groups,reference,previous):
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = old.omissions(r,third)
    nd = len(tags)
    # More iterations for the point bound than for the resampling certificates.
    batches = [bracket(groups,w[:1],2048)]
    batches += [bracket(groups,w[i:i+40],96) for i in range(1,nd,40)]
    sampled = [w@reference]
    for block in old.draws(r,third,2048):
        batches.append(bracket(groups,block,96))
        sampled.append(block@reference)
    lower,upper,signs,mix = (np.concatenate(part) for part in zip(*batches,strict=True))
    file = ROOT/'2026-12-21-growth-1063/scores'/(key+'.npz')
    assert base.digest(file)==previous['files'][file.name]
    with np.load(file) as f:
        assert f['omissions'].tolist()==tags and f['groups'][:2].tolist()==['all','matched']
        ref = f['sampled'][:,[-1]]
        np.testing.assert_allclose(np.concatenate(sampled),ref[:,0],rtol=0.,atol=TOL)
        # Reinclude the 1063 nominee in both fields.
        best = ref+np.minimum(0.,f['gains'][:,:2])
    with (OUT/file.name).open('xb') as handle:
        np.savez_compressed(handle,lower=lower,upper=upper,signs=signs,diagnostic_mix=mix,
                            best=best,tags=tags)
    row = dict(wells=len(r),pairs=int(r.pair.nunique()),omissions=nd-1,draws=len(best)-nd,
               floor=lower[0]-TOL,feasible=upper[0]+TOL,
               gap_percentiles=np.quantile(upper-lower,[.5,.95,1.]).tolist())
    for name,rival in zip(['all','matched'],best.T,strict=True):
        row[name] = dict(rival=rival[0],**describe(rival-lower+TOL,nd))
    print(key,row['floor'],row['feasible'],row['gap_percentiles'],row['all']['endpoints']['0.975'],flush=True)
    return row


def main():
    assert __debug__
    previous = receipt('1063','scores')
    assert previous['outcomes']==old.SCORED
    read = base.release('nci_unmeasured_scored',old.SCORED,manifest='release.sha256')
    panels = {}
    for site in ('FF','FG'):
        r = base.roster(site,'held')
        x,c,n,reference = features(site,r)
        with np.load(read('held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        count = r.groupby('pair').line.transform('nunique').to_numpy()
        for view,m in [('date',count>0),('experiment',count>0),('single',count==1),('multiple',count>1)]:
            k = site+'_'+view
            groups = [x[m]-y[m,None],c[m],n[m]]
            panels[k] = evaluate(k,r[m],groups,abs(reference[m]-y[m]),previous)
    files = {f.name:base.digest(f) for f in sorted(OUT.glob('*.npz'))}
    excluded = {k:any(panels[s+'_date'][k]['excluded'] for s in ('FF','FG'))
                for k in ('all','matched')}
    summary = dict(study=1069,pins=PINS,coverage=archive.PINS['coverage'],roster=base.ROSTER,
                   outcomes=old.SCORED,plan=base.digest(Path('docs/growth1069_plan.md')),
                   source=base.digest(Path(__file__)),files=files,excluded=excluded,panels=panels)
    archive.write(OUT/'summary.json',summary)


if __name__=='__main__':
    main()
