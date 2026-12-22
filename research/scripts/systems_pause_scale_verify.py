"""1023. Independently solve the optimistic loss bounds and reproduce both score ledgers."""
from pathlib import Path
import sys
import numpy as np
from scripts import systems_pause_verify as v

OUT = v.HOME.with_name('2026-12-19-systems-pause-scale')
FIT = '240ee193092784b7e62ab8d02a9ea957f02f060aec25f045acedd32b696f363c'
SCORE = '010e1e156f4158a4114ca927250b031e6fd6cfe43cb7d4b7e58a237212eef835'
NEW = 'c51013bda8d47e07415ee50939b012d7f962b49cfc1cc1d377980dcfb822db79'


def geometry(x,y,minutes,table):
    a = max(0.,np.linalg.lstsq(x.reshape(-1,1),y.ravel(),rcond=None)[0].item())
    initial = np.linalg.norm(y-x)**2
    residual = np.linalg.norm(y-a*x)**2
    def left(axis):
        # Projection length from the unit vector, without constructing component multipliers.
        norm = np.linalg.norm(x,axis=axis,keepdims=True)
        axis_x = x/np.where(norm==0.,1.,norm)
        return float(np.sum((y-axis_x*np.maximum(0.,np.sum(axis_x*y,axis=axis,keepdims=True)))**2))/initial
    gaps = [v.near([a,initial,residual,1.-residual/initial,left(0),left(1)],
                   [table[k] for k in ('multiplier','squared_change','residual','explained','per_gene_residual','per_clock_residual')],1.e-9)]
    for i,cl in enumerate(table['clocks']):
        assert cl['minutes']==minutes[i]
        before,after = abs(y[i]-x[i]),abs(y[i]-a*x[i])
        gaps.append(v.near([before@before,after@after,before.mean(),after.mean()],
                           [cl[k] for k in ('change','residual','movement','after_scale')]))
        if cl['residual_share'] is not None:
            gaps.append(v.near(after@after/residual,cl['residual_share']))
    return max(gaps)


def optimal(x,y,w,a,loss):
    """The one-sided slopes enclose zero unless the multiplier is at its boundary."""
    assert a>=0.
    v.near(loss,w@abs(y-a*x))
    z = a*x-y
    inside = abs(z)<=1.e-12
    gradient = w@np.where(inside,0.,np.sign(z)*x)
    width = w@np.where(inside,abs(x),0.)
    assert gradient+width>=-1.e-10
    assert a==0. or gradient-width<=1.e-10


def bound(p,y,group,u):
    """The loss is piecewise linear on the positive half-line. Follow jumps of its derivative."""
    ids = np.flatnonzero(np.sign(p)*np.sign(y)>0.)
    order = np.argsort(abs(y[ids]/p[ids]))
    index = ids[order]
    breaks = np.r_[0.,abs(y[index]/p[index])]
    jumps = np.zeros((2,len(breaks),u.shape[1]))
    cols = group[index]
    # At zero the intercept is MAE against zero. Only positive breakpoints can reduce it.
    slope = abs(p).astype(float)
    slope[index] *= -1.
    jumps[0,0] = np.bincount(group,weights=slope,minlength=u.shape[1])
    jumps[1,0] = np.bincount(group,weights=abs(y),minlength=u.shape[1])
    jumps[0,np.arange(1,len(breaks)),cols] = 2.*abs(p[index])
    jumps[1,np.arange(1,len(breaks)),cols] = -2.*abs(y[index])
    np.cumsum(jumps,axis=1,out=jumps)
    # Binary lifting locates the last strictly decreasing interval in each draw.
    cursor = np.full(len(u),-1)
    for k in reversed(range(len(breaks).bit_length())):
        at = np.minimum(cursor+(1<<k),len(breaks)-1)
        down = (u*jumps[0,at]).sum(1)<0.
        cursor[down] = at[down]
    point = np.minimum(cursor+1,len(breaks)-1)
    lines = jumps[0,point]*breaks[point,None]+jumps[1,point]
    return (u*lines).sum(1)


def crosscheck(report,before,after):
    gain = before-after
    pct = 100.*gain/before
    return max(v.near([report['gain'],report['gain_pct']],[gain[0],pct[0]]),
               v.near(report['omissions'],gain[1:-16384]),
               v.near(report['interval'],v.quantiles(gain[-16384:])[2:4]),
               v.near(report['interval_pct'],v.quantiles(pct[-16384:])[2:4]))


def comparison(legacy,field,label,old,proposed):
    row, = [r for r in legacy['runs']['16384'][field] if r['comparison']==label]
    check = dict(gain=row['gain'],gain_pct=row['gain_pct'],omissions=row['omissions'],
                 interval=[row['lower_97_5'],row['upper_97_5']],
                 interval_pct=[row['lower_pct_97_5'],row['upper_pct_97_5']])
    return max(crosscheck(check,old,proposed),v.near([row['loss'],row['rival_loss']],[proposed[0],old[0]]))


def panel(obs,bank,meta,summary,clock,alpha,previous,current):
    order = {k:i for i,k in enumerate(bank[0]['genes'])}
    roster = summary['chromosomes']
    assert roster==previous['genes_by_chromosome']
    fields = summary['series']
    assert fields==previous['series']
    program = summary['readout']
    if current is not None:
        assert current['series']==fields and current['genes_by_chromosome']==roster
    available = {str(int(x)) for name in fields for x in obs[name][1]}
    assert set(summary['views'])=={'all',*available}
    error = dict(point=0.,draw=0.,legacy=0.,new=None)
    for key,z in summary['views'].items():
        blocks = []
        sizes = []
        for j,name in enumerate(fields):
            names,times,y = obs[name]
            i,t = np.where(np.isfinite(y))
            selected = np.array([order.get(k,-1) for k in names])[i]
            keep = (selected!=-1)&meta['include'][selected]
            if key!='all':
                keep &= times[t]==int(key)
            i,t,g = i[keep],t[keep],selected[keep]
            assert len(g)==z['counts'][j]
            if not len(g):
                continue
            slots = np.searchsorted(clock,times[t])
            c = np.array([roster.index(k) for k in meta['chromosome'][g]])
            blocks.append(np.stack([c+len(sizes)*len(roster),y[i,t],*[b[program][slots,g] for b in bank]]))
            sizes.append(np.bincount(c,minlength=len(roster)))
        assert z['empty']==0
        u = v.draws(np.array(sizes),16384,637)
        groups,y,x,q = np.column_stack(blocks)
        groups = groups.astype(int)
        prior,new = z['multiplier']
        estimates = [0.,x,alpha*x,q,prior*x,new*q]
        scores = []
        for p,(label,recorded) in zip(estimates,z['loss'].items(),strict=True):
            raw = abs(y-p)
            grouped = np.array([np.sum(raw[groups==i]) for i in range(u.shape[1])])
            scores.append(u@grouped)
            error['point'] = max(error['point'],v.near(scores[-1][0],recorded))
        for i,p,a in [(4,x,prior),(5,q,new)]:
            optimal(p,y,u[0,groups],a,scores[i][0])
            scores[i] = bound(p,y,groups,u)
            error['point'] = max(error['point'],v.near(scores[i][0],z['loss'][('best_old','best_new')[i-4]]))
        for label,j,k in [('raw',1,3),('scale',1,2),('residual',2,3),('zero',0,3),('oracle',4,5)]:
            error['draw'] = max(error['draw'],crosscheck(z['contrasts'][label],scores[j],scores[k]))
        if key=='all':
            error['legacy'] = comparison(previous,'731.coupled','zero',scores[0],scores[1])
            if current is not None:
                error['new'] = max(comparison(current,'1022.coupled','zero',scores[0],scores[3]),
                                   comparison(current,'1022.coupled','731.coupled',scores[1],scores[3]))
    return error


def main(pin=None):
    assert __debug__
    receipt = v.read(OUT/'summary.json',SCORE)
    fit = v.read(OUT/'geometry.json',FIT)
    assert receipt['geometry']==FIT and fit['old']==v.ISSUE and fit['new']==NEW
    assert v.digest(Path('docs/systems_pause_scale_plan.md'))==fit['plan']
    assert v.digest(Path('scripts/systems_pause_scale.py'))==fit['code']
    prior = v.model.folder('translation-cell-test')/'scores'
    legacy = v.read(prior/'comparisons.json.gz',v.PRIOR)
    assert set(legacy['files'])==set(receipt['panels']) and len(legacy['files'])==44
    source = v.HOME/'scores'
    if pin:
        scored = v.read(source/'comparisons.json.gz',pin)
        assert scored['issued']==NEW and scored['prior']==v.PRIOR
        assert set(scored['files'])==set(legacy['files'])
    older = v.model.folder('sequence-cell')/'issued'
    bank = []
    for path,info in [(older,v.read(older/'issued.json',v.ISSUE)),(v.HOME/'issued',v.read(v.HOME/'issued.json',NEW))]:
        packet = path/'coupled.npz'
        assert v.digest(packet)==info['files']['coupled.npz']
        with np.load(packet) as z:
            bank.append({k:z[k] for k in ('genes','minutes','rna','protein')})
    atlas = v.model.folder('atlas')/'issued'
    meta = v.arrays(atlas,v.read(atlas/'issued.json',v.historical.ATLAS),'metadata.npz')
    clock = np.array(fit['minutes'])
    for row in bank:
        np.testing.assert_array_equal(row['genes'],meta['genes'])
        np.testing.assert_array_equal(row['minutes'],clock)
    gaps = {k:geometry(bank[0][k],bank[1][k],clock,x) for k,x in fit['readouts'].items()}
    obs = v.assays(legacy['assays'])
    direct = meta['modeled']
    reach = meta['pathway_reachable']|meta['gpr_reachable']
    masks = dict(coding=np.ones_like(direct),modeled=direct,peers=~direct&reach,other=~direct&~reach)
    reviews = {}
    for key,summary in receipt['panels'].items():
        name,axis = key.rsplit('_',1)
        kind = 'protein' if name.endswith('protein') else 'rna'
        assert summary['readout']==kind
        meta['include'] = masks[axis]
        previous = v.read(prior/key/'comparisons.json.gz',legacy['files'][key])
        current = v.read(source/key/'comparisons.json.gz',scored['files'][key]) if pin else None
        reviews[key] = panel(obs,bank,meta,summary,clock,fit['readouts'][kind]['multiplier'],previous,current)
        print(key,reviews[key],flush=True)
    import json
    report = dict(study=1023,geometry=FIT,scores=SCORE,legacy=v.PRIOR,current=pin,
                  reviewer=v.digest(Path(__file__)),geometry_gap=gaps,errors=reviews)
    path = OUT/('verification.json' if pin else 'preliminary.json')
    with path.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
    print(v.digest(path),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
