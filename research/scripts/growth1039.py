"""Study 1039. Estimate shared assay variation from purged calibration errors."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, sparse
from scripts import systems_growth_recovery as base


OUT = base.ROOT/'analyses/2026-12-21-growth-1039'
PLAN = Path('docs/growth1039_plan.md')
ROOT = base.ROOT/'analyses'
PINS = {
    'consensus_linked':'ab178f7548f7f79f700df67eb903baef5ecf2ba7d058c6875e8e9eb7126694b4',
    'consensus':'8540ede73508a1d5d2671521f279fba826b15da130923db08479f4833a23f195',
    'geometry':'7f39ee23ff12348b255ce12259ea7b9d8426c430895e8584c341040712fba5d4',
    'coverage':'2e04dac8a1be559a7500abb1e0a5262646fed9fe90811fb7484a8964e99da471',
    'conditional':'298ddf6a9098c3e8aed9e4b72b91b1c27d7133b83cd82a945fba933023bb5df0',
}
FACTORS = dict(line=['line'],day=['date'],pair=['pair'],drug=['drug'],
               line_drug=['line','drug'],line_day=['line','date'],
               day_drug=['date','drug'],line_day_drug=['line','date','drug'],
               plate=['experiment','plate'])
TIME = ('day','line_day','day_drug','line_day_drug')
NAMES = [k+'1039' for k in ('anchor','larger','all','gaussian','no_plate','timeless',
                             'line_day','pointwise','reverse','crossed')]


def design(rows,n):
    """Use only factors observed at calibration. Two incidence entries per drug term."""
    matrices = {}
    for key,terms in FACTORS.items():
        copies = [rows]
        if 'drug' in terms:
            copies = [rows.assign(drug=rows[k]) for k in ('first','second')]
        labels = [pd.MultiIndex.from_frame(r[terms]) for r in copies]
        support = labels[0][:n]
        if len(labels)==2:
            support = support.append(labels[1][:n])
        support = support.unique()
        col = np.concatenate([support.get_indexer(x) for x in labels])
        row = np.tile(np.arange(len(rows)),len(labels))
        ok = col>=0
        matrices[key] = sparse.csr_matrix((np.ones(ok.sum()),(row[ok],col[ok])),
                                          shape=(len(rows),len(support)))
    return matrices


def moments(matrices,y):
    # Regress y_i*y_j on shared group counts for all unordered distinct rows.
    # tr(AA' BB') = ||A'B||². Remove self-products before dividing by two.
    x = [a[:len(y)] for a in matrices.values()]
    d = np.column_stack([a.multiply(a).sum(1).A1 for a in x])
    gram = np.zeros((len(x),len(x)))
    def ss(t):
        return t@t
    for i,a in enumerate(x):
        for j in range(i+1):
            gram[i,j] = gram[j,i] = ss((a.T@x[j]).data)
    rhs = np.array([ss(a.T@y) for a in x])
    return (gram-d.T@d)/2.,(rhs-d.T@(y*y))/2.


def scales(matrices,y):
    gram,rhs = moments(matrices,y)
    lower = np.linalg.cholesky(gram+1000.*np.eye(len(gram)))
    var = optimize.nnls(lower.T,np.linalg.solve(lower,rhs+250.))[0]
    diagonal = [a[:len(y)].multiply(a[:len(y)]).sum()/len(y) for a in matrices.values()]
    noise = max(16.,np.mean(y*y)-var@diagonal)
    return var,noise


def solve(matrices,y,var,noise,steps):
    """Huber ridge. Save each linear solution so normal equations can be checked."""
    x = sparse.hstack([a*np.sqrt(v) for v,a in zip(var,matrices.values(),strict=True)],format='csr')
    train = x[:len(y)]
    n = train.shape[1]
    weight = np.ones(len(y))
    saved = []
    for _ in range(steps):
        def normal(b):
            return train.T@(weight*(train@b))+noise*b
        diagonal = train.power(2).T@weight+noise
        op = sparse.linalg.LinearOperator((n,n),normal)
        pre = sparse.linalg.LinearOperator((n,n),lambda b:b/diagonal)
        beta,status = sparse.linalg.cg(op,train.T@(weight*y),M=pre,rtol=1.e-11,maxiter=3000)
        assert status==0 and np.isfinite(beta).all()
        saved.append(beta)
        weight = np.minimum(1.,1.5*np.sqrt(noise)/np.maximum(abs(y-train@beta),1.e-12))
    cols = np.cumsum([a.shape[1] for a in matrices.values()])
    return np.column_stack([a[len(y):]@b*np.sqrt(v) for a,b,v in
            zip(matrices.values(),np.split(beta,cols[:-1]),var,strict=True)]),np.array(saved)


def archived(study,file):
    receipt = Path('results/systems_growth_'+study+'_issued.json')
    assert base.digest(receipt)==PINS[study]
    root = ROOT/('2026-12-19-systems-growth-'+study.replace('_linked','/linked'))
    path = root/'issued'/file
    assert path.is_file() and not path.is_symlink()
    assert base.digest(path)==json.loads(receipt.read_text())['files'][file]
    return np.load(path)


def calibration():
    dev = pd.concat([base.roster(site,'development') for site in base.SIZES],ignore_index=True)
    with archived('consensus_linked','training.npz') as z:
        np.testing.assert_array_equal(dev.center,z['ids'])
        plate = dev.groupby(['site','experiment','plate']).ngroup().to_numpy()
        visits = np.zeros(len(dev),int)
        for k in range(4):
            train,val = z['train'+str(k)],z['validation'+str(k)]
            assert set(dev.pair.iloc[train]).isdisjoint(dev.pair.iloc[val])
            assert set(plate[train]).isdisjoint(plate[val])
            np.add.at(visits,val,1)
        assert (visits==1).all()
        mean = z['pred'][:len(dev)].mean(1)
    read = base.release('nci_replicates_historical',base.FEATURE,'2026-12-17-nci-replicates/')
    for site in base.SIZES:
        use = dev.site.eq(site)
        r = dev.loc[use].reset_index(drop=True)
        q = base.roster(site,'held')
        base.separate(r,q)
        assert set(q.center).isdisjoint(r.center)
        for phase in ('development','held'):
            rec = json.loads(read(site+'_'+phase+'.json').read_text())
            assert all(rec[k]==0 for k in ('record_overlap','line_pair_overlap','plate_overlap'))
        with np.load(read(site+'_development.npz')) as z:
            np.testing.assert_array_equal(r.center,z['ids'])
            residual = z['y']-mean[use]
        assert np.isfinite(residual).all()
        yield site,r,q,residual


def starts(site,rows):
    values = {}
    for study in ('geometry','consensus','coverage','conditional'):
        with archived(study,site+'.npz') as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            values.update(zip(z['names'],z['values'].T,strict=True))
            if study=='coverage':
                count = z['donors']
            elif study=='conditional':
                np.testing.assert_array_equal(count,z['donors'])
                high = z['high']>110.
    a = (values['geometry951']+values['no_experts974'])/2.
    b = (values['linear979']+values['uncorrected979'])/2.
    return a,b,values['low979'],values['conditional1033'],count,high


def issue():
    assert __debug__ and PLAN.exists()
    folder = OUT/'issued'
    folder.mkdir()
    details,files = {},{}
    for site,r,q,residual in calibration():
        a,b,low,old,count,high = starts(site,q)
        anchor = b if np.median(count)>=30 else a
        x = design(pd.concat([r,q],ignore_index=True),len(r))
        y = residual.clip(-20.,20.)
        var,noise = scales(x,y)
        effects,coef = solve(x,y,var,noise,4)
        xf = {k:v for k,v in x.items() if k!='plate'}
        vf,nf = scales(xf,y)
        free,cf = solve(xf,y,vf,nf,4)
        def timed(e):
            return e[:,[list(x).index(k) for k in TIME]].sum(1)
        # Reuse the initial Gaussian solution for the non-robust control.
        split = np.cumsum([m.shape[1] for m in x.values()])[:-1]
        normal = np.column_stack([m[len(r):]@c*np.sqrt(v) for m,c,v in
                              zip(x.values(),np.split(coef[0],split),var,strict=True)])
        change = timed(effects)/2.
        timeless = effects.sum(1)-2.*change
        pred = np.column_stack([anchor,anchor+1.5*change,anchor+.5*effects.sum(1),
                                anchor+.5*timed(normal),anchor+.5*timed(free),anchor+.5*timeless,
                                anchor+.5*effects[:,list(x).index('line_day')],
                                .5*(low+b)+change,anchor-change,anchor+change])
        assert np.isfinite(pred).all() and pred.shape==(len(q),10)
        out = folder/(site+'.npz')
        np.savez(out,ids=q.center.to_numpy(),names=NAMES,values=pred,high=high,old=old,
                 left=a,right=b,low=low,counts=count,var=var,noise=noise,coef=coef,
                 without_var=vf,without_noise=nf,without_coef=cf)
        files[out.name] = base.digest(out)
        details[site] = dict(variance=dict(zip(x,var)),noise=noise,median_donors=np.median(count),
            train=len(r),queries=len(q),same_day_line=int(x['line_day'][len(r):].nnz),
            mean_abs_change=float(np.mean(abs(change))),nonzero=int((change!=0.).sum()))
        print(site,details[site],flush=True)
    receipt = dict(study=1039,plan=base.digest(PLAN),lock=base.digest(OUT/'frozen.sha256'),
                   inputs=PINS,roster=base.ROSTER,training=base.FEATURE,files=files,sites=details,names=NAMES)
    write(folder/'issued.json',receipt)


def write(path,record):
    with path.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print(path,base.digest(path),flush=True)


if __name__=='__main__':
    issue()
