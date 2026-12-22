"""Forward study 699 using the two issued source assays, without destination data."""
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_elongation_issue as parent
from scripts import systems_setpoint_issue as shared
from scripts.systems_promoters_issue import CLOCKS, digest, REPO, inventory, resources
from vhcell.systems_elongation import observe, measurements as nuclear, occupancy, proteins
from vhcell.systems_processing import MODES, TIMES, measurements, infer, propagate, basis

PLAN = '9433ca49fd7406553a72d2ec397ef7036f1ae37f188b143e40511de45a6397f3'
SHARED = '97d8e6da63df8ed5ccf4c6e57ae11f952ae6448bb6a228a016f88c27b458d71f'
RNA = 'de918ebd2e62e1aa988898e3495b2366139786e5679efd9ba731bb78cccec17e'
STRICT = '0585108ad562e9bf152de48c354465c629ebb777f6480e5fbb6f686698ce2846'
STRICT_CURVES = '991ae8e84c24476685dcd52d5f34b8c3765944b946609dc6b04fb7a3dab4ba9e'
CODE = (*shared.CODE,'src/vhcell/systems_processing.py','scripts/systems_processing_issue.py')


def integrate(net,links,clock,starts,delay,pre,loss,subdivide):
    times = parent.grid(clock,subdivide)
    take = np.searchsorted(times,clock)
    np.testing.assert_array_equal(times[take],clock)
    # Discard intermediate concentrations before solving the common ribosome balance.
    precursor,mature = propagate(clock,times,np.exp2(starts),delay,pre,net.r,loss)
    saved = dict(precursor=np.log2(precursor[take]),rna=np.log2(mature[take]))
    del precursor
    bound,free = occupancy(net,mature)
    del mature
    protein,excess = proteins(net,links,bound,times,False)
    saved.update(protein=np.log2(protein[take]),engaged=np.log2(bound[take]),
                 free=free[take],provisional=excess[take])
    if not all(np.isfinite(v).all() for v in saved.values()) or (excess<0).any():
        raise ArithmeticError('Invalid concentrations')
    return saved


def read_packets(earlier,primary,review,genes,clock):
    old = inventory(earlier/'issued',SHARED,['posterior.npz'])
    source = inventory(primary/'issued',RNA,['nascent.npz'])
    if digest(review/'strict.json')!=STRICT or digest(review/'strict.npz')!=STRICT_CURVES:
        raise ValueError('Unverified RNA map')
    with np.load(old['posterior.npz']) as f:
        np.testing.assert_equal(f['genes'],genes)
        np.testing.assert_equal(f['minutes'],clock)
        component,previous = f['shared'],f['log_starts'].T
    packets = []
    for path in (review/'strict.npz',source['nascent.npz']):
        with np.load(path) as bank:
            np.testing.assert_equal(bank['genes'],genes)
            np.testing.assert_equal(bank['minutes'],np.r_[0.,TIMES])
            np.testing.assert_equal(bank['channels'],['exon','intron','proximal','distal'])
            packets.append({k:bank[k] for k in ('log2fc','retained','control_omissions','variance','mad')})
    return component,previous,packets


def issue(dest,earlier,primary,review,table,*folders):
    roots = dict(zip(parent.BANK,folders,strict=True))
    target = dest/'issued'
    sources = [roots[k]/'issued'/name for k,(_, *names) in parent.BANK.items()
               for name in ('issued.json',*names)]
    sources += [earlier/'issued'/'issued.json',earlier/'issued'/'posterior.npz',review/'strict.json',
                review/'strict.npz',primary/'issued'/'issued.json',primary/'issued'/'nascent.npz']
    outputs = [target/name for name in ('forecasts.npz','posterior.npz','issued.json')]
    sys.addaudithook(parent.previous.sites.audit([*sources,table,*outputs]))
    if digest(REPO/'docs/repeat_systems_processing_plan.md')!=PLAN:
        raise ValueError('Protocol mismatch')
    meta = dict(study=699,plan=PLAN,nominee=MODES[0],parent=SHARED,rna=RNA,strict=STRICT,
                inputs={k:v[0] for k,v in parent.BANK.items()},
                code={k:digest(REPO/k) for k in CODE},complexes=digest(table),modes={})
    resources()
    net,links,baseline,positions,spans,pol,hist = parent.inputs(roots,table)
    clock = np.array(CLOCKS,dtype=float)
    component,previous,packets = read_packets(earlier,primary,review,net.genes,clock)
    lag = spans/2000.
    op = observe(clock,positions,2000.)
    y,r,_ = nuclear(pol,hist,'elongation')
    target.mkdir()
    forecasts = {k:np.empty((len(MODES),len(clock),len(net.genes))) for k in ('rna','protein')}

    for i,mode in enumerate(MODES):
        resources()
        pre = np.log(2.)/{'one_minute':1.,'five_minutes':5.}.get(mode,2.5)
        extra = measurements(packets[int(mode=='broad')],mode)
        local = infer(clock,baseline,component,lag,net.r,pre,op,y,r,extra,mode)
        del extra
        starts = np.clip(local['starts'],-4.,4.)
        loss = np.clip(local['loss'],-1.5,1.5)
        if mode=='no_rna':
            meta['replay'] = float(abs(starts-previous).max())
            if meta['replay']>1.e-10 or loss.any():
                raise ArithmeticError('Parent fit mismatch')
        if mode in ('no_exons','no_loss') and loss.any():
            raise ArithmeticError('Unexpected loss effect')
        stock = integrate(net,links,clock,starts,lag,pre,loss,1)
        if i==0:
            finer = integrate(net,links,clock,starts,lag,pre,loss,2)
            meta['precision'] = {k:float(abs(v-finer[k]).max()) for k,v in stock.items()}
            if max(meta['precision'][k] for k in ('rna','protein'))>=.005:
                raise ArithmeticError('Time step check failed '+str(meta['precision']))
            with outputs[1].open('xb') as f:
                np.savez_compressed(f,genes=net.genes,minutes=clock,log_starts=starts.T,
                                    baseline=baseline,half_min=np.log(2.)/net.r,transit=lag,
                                    loss_coefficients=loss,log_removal=-basis(clock)@loss.T,
                                    probability=local['probability'],**stock)
        for k in forecasts:
            forecasts[k][i] = stock[k]
        entry = dict(changed_starts=int((abs(starts-previous).max(1)>.01).sum()),
                     loss_genes=int((abs(loss).max(1)>.01).sum()),
                     clipped=int((abs(starts)==4).sum()),loss_clipped=int((abs(loss)==1.5).sum()))
        for k in forecasts:
            entry[k]=[int((abs(row)>.1).sum()) for row in stock[k]]
        meta['modes'][mode] = entry
        print(mode,entry,flush=True)
    with outputs[0].open('xb') as f:
        np.savez_compressed(f,names=MODES,genes=net.genes,minutes=clock,**forecasts)
    if any(digest(REPO/p)!=v for p,v in meta['code'].items()):
        raise ValueError('Changed program')
    meta['files'] = {p.name:digest(p) for p in outputs[:2]}
    with outputs[2].open('x') as out:
        print(json.dumps(meta,indent=2,allow_nan=False),file=out)
    print('Issued',digest(outputs[2]),flush=True)


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:]))
