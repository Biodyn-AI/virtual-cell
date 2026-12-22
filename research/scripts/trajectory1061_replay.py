"""Supplement for the original 1061 replay driver's shadowed module name."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scripts.trajectory1061_verify import before,controls,early,fit,forecasts,old,pulse,review,score


def names_from(labels):
    previous = early.competition(labels,[True]*len(labels))[0]
    return controls()[0]+before.controls()[0]+previous


def verify(root,pin,issued):
    if not __debug__:
        raise RuntimeError('Assertions required')
    score.verify_files(root,issued)
    saved = old.read(root/'scores/summary.json.gz',pin)
    assert saved['issued']==issued and saved['prior']==score.SCORES
    record,earlier,history,obs,meta,_ = score.inputs()
    panels = saved['panels']
    assert list(panels)==score.SITES
    packet = dict(forecasts={},panels={},score=pin)
    prepared = {}
    for lab in fit.RECEIVERS:
        prepared[lab],gap = forecasts(root,obs,lab)
        print(lab,gap,flush=True)
        packet['forecasts'][lab] = gap
    _,parts = controls()
    names = names_from(history['models']['rna'])
    group = dict(local=np.arange(1,248),previous=np.arange(248,len(names)),union=np.arange(1,len(names)),
                 transfer=np.arange(248,496),pre1053=np.arange(496,len(names)),mixture=np.array([248]),
                 early=np.array([names.index('1050.erk')]),parent=np.array([names.index('1022.coupled')]))
    index = {s:i for i,s in enumerate(meta['genes'])}
    for key,rows in panels.items():
        info,counts,original = old.packet(pulse.BASE/'scores'/key,history['files'][key])
        mid = np.load(pulse.check(score.prior.PRIOR/'scores'/(key+'.npy'),earlier['files'][key]))
        last = np.load(pulse.check(score.ROOT/'scores'/(key+'.npy'),record['files'][key]))
        new = np.load(pulse.check(root/'scores'/(key+'.npy'),saved['files'][key]))
        err = 0.
        for j,series in enumerate(info['series']):
            x,q = prepared['Kiselev' if series=='GSE69822' else 'Weizmann']
            syms,clock,values = obs[series]
            lookup = [i for i,g in enumerate(syms) if g in index and
                      (key.endswith('coding') or meta['modeled'][index[g]])]
            genes = np.array([index[syms[i]] for i in lookup])
            for c,chrom in enumerate(info['genes_by_chromosome']):
                use = meta['chromosome'][genes]==chrom
                z = x[:,genes[use]][:,:,[list(q).index(t) for t in clock]]
                y = values[lookup][use]
                assert np.isfinite(y).sum()==counts[j,c]
                loss = [np.nansum(abs(w*z[a]+(1-w)*z[b]-y)) for a,b,w in parts]
                err = max(err,old.near(loss,new[j,c],tol=2.e-8))
        gap = review(np.concatenate([new,last,mid,original],axis=2),names,group,counts,rows)
        packet['panels'][key] = dict(rows=len(rows),scores=err,intervals=gap)
        print(key,err,gap,flush=True)
        del original
    for key in ('union','previous','transfer','1061.flat','1061.zero_mean',
                '1061.parent','1061.empirical','1061.self'):
        rows = [panels[k][key] for k in early.PRIMARY]
        lead = all(min(r['omissions'])>0 and r['lower_97_5']>0 and r['gain']>0 for r in rows)
        assert lead==saved['passed'][key]
    with pulse.check(root/'scores/comparisons.csv',saved['table']).open() as f:
        reader = csv.DictReader(f)
        for key,panel in panels.items():
            for r in panel.values():
                row = next(reader)
                assert row.pop('panel')==key and float(row.pop('worst_omission'))==min(r['omissions'])
                assert row=={k:str(v) for k,v in r.items() if k not in ('retained','omissions')}
        assert next(reader,None) is None
    with (root/'verification.json').open('x') as out:
        json.dump(packet,out,indent=2)


if __name__=='__main__':
    verify(Path(sys.argv[1]),*sys.argv[2:])
