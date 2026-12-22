"""1065. Keep the two-source transfer contest separate from other assay histories."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scripts import trajectory1065_issue as fit
from scripts import trajectory1061_score as old
from scripts.trajectory1061_score import pulse,early

ISSUE = 'bf9f1919dbd30eaa15e73060a90018974e475267a52e6278102f68a063100cd6'
PARENT = 'a2582c8b72f8cec63812353c56bcad753110fe2a06f86dff76360dce241b4ca5'
REVIEW = '4e754bc60fc0aa1d5a38816823ff7ba1e5984ce85d1f986946a87bcf623b5560'
BEFORE = pulse.HOME/'2026-12-21-trajectory-1061'


def roster(previous):
    labels,spec = early.build_field(fit.NAMES)
    ids = [0]+[k for k,(i,j,_) in enumerate(spec) if i*j>0]
    names = [labels[i] for i in ids]+previous
    assert len(set(names))==len(names) and len(ids)==248
    fields = dict(local=np.arange(1,248),previous=np.arange(248,744),transfer=np.arange(1,744),
                  wider=np.arange(1,len(names)),shared=np.array([248]),mixture=np.array([496]))
    return names,[spec[i] for i in ids],fields


def decision(panels):
    def passes(key):
        return all(min(r['gain'],r['lower_97_5'],*r['omissions'])>0 for r in
                   (panels[k][key] for k in early.PRIMARY))
    ok = passes('transfer')
    return ok,passes('wider'),ok and all(passes('1065.'+k) for k in ['start','constant','no_adapt'])


def inputs(root):
    pulse.check('results/trajectory1065_issued.sha256',ISSUE)
    for line in pulse.check(root/'issued.sha256',ISSUE).read_text().splitlines():
        h,name = line.split('  ',1)
        pulse.check(root/name,h)
        if name=='issue.sha256':
            pulse.lock(root,'issue',h)
    pulse.check('docs/trajectory1065_plan.md',fit.PLAN)
    pulse.check('results/trajectory1061_scores.json.gz',PARENT)
    pulse.check('results/trajectory1061_verification.json',REVIEW)
    reference = old.old.read(BEFORE/'scores/summary.json.gz',PARENT)
    assert reference['prior']==old.SCORES
    return (reference,*old.inputs())


def history_tables(key,reference,record,earlier,history):
    info,counts,base = old.old.packet(pulse.BASE/'scores'/key,history['files'][key])
    def saved(folder,receipt):
        return np.load(pulse.check(folder/'scores'/(key+'.npy'),receipt['files'][key]))
    return info,counts,[saved(BEFORE,reference),saved(old.ROOT,record),saved(old.prior.PRIOR,earlier),base]


def panel(root,key,ledger,reference,record,earlier,history,obs,meta,minutes):
    names,parts,groups = ledger
    info,counts,past = history_tables(key,reference,record,earlier,history)
    lab = 'Kiselev' if key.startswith('GSE69822') else 'Weizmann'
    with np.load(root/(lab+'.npz')) as f:
        np.testing.assert_array_equal(f['genes'],meta['genes'])
        np.testing.assert_array_equal(f['models'],fit.NAMES)
        np.testing.assert_array_equal(f['sources'],fit.old.sources(lab))
        pred,times = f['predictions'],f['minutes']
    totals = []
    for i,series in enumerate(info['series']):
        assert series in fit.old.RECEIVERS[lab]
        cov,g,t,c,y = old.old.align(meta,minutes,obs[series],key.rsplit('_',1)[1],info['genes_by_chromosome'])
        assert cov==history['coverage'][series+'_'+key.rsplit('_',1)[1]]
        np.testing.assert_array_equal(np.bincount(c,minlength=counts.shape[1]),counts[i])
        clock,ids = np.unique(minutes[t],return_inverse=True)
        x = old.prior.entries(pred,times,clock,g,ids)
        value = early.measure(x,c,y,counts.shape[1],parts)
        # Both reused baselines must reproduce the archived chromosome errors.
        old.old.near(value[:,[10,13]],past[0][i][:,[5,13]],tol=2.e-8)
        totals.append(value)
    fresh = np.stack(totals)
    full = np.concatenate([fresh,*past],axis=2)
    rows = early.compare(full,counts,names,14,{names[0]:groups},16384,637)[names[0]]
    expected = set(groups)|set(fit.NAMES[1:])|{r['winner'] for r in rows if r['comparison'] in groups}
    assert len(rows)==len(expected) and {r['comparison'] for r in rows}==expected
    return fresh,rows


def score(root,lock):
    pulse.lock(root,'score',lock)
    base = inputs(root)
    ledger = roster(old.roster(base[3]['models']['rna'])[0])
    assert ledger[0][248]=='1061.shared' and ledger[0][496]=='1053.mixture'
    dest = root/'scores'
    dest.mkdir()
    panels,files,table = {},{},[]
    for key in old.SITES:
        totals,rows = panel(root,key,ledger,*base)
        path = dest/(key+'.npy')
        with path.open('xb') as f:
            np.save(f,totals)
        files[key] = pulse.digest(path)
        panels[key] = {r['comparison']:r for r in rows}
        print(key,{k:round(panels[key][k]['gain_pct'],5) for k in
                  ['1065.flat','1065.start','shared','transfer','wider']},panels[key]['transfer']['winner'],flush=True)
        for row in rows:
            table.append(dict(panel=key,**{k:v for k,v in row.items() if k not in ('retained','omissions')},
                              worst_omission=min(row['omissions'])))
    with (dest/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=table[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    ok,wide,bio = decision(panels)
    proof = dict(study=1065,issued=ISSUE,lock=lock,prior=PARENT,panels=panels,files=files,
                 table=pulse.digest(dest/'comparisons.csv'),passed=ok,wider=wide,attribution=bio)
    with (dest/'summary.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(proof,allow_nan=False).encode(),mtime=0))
    print(pulse.digest(dest/'summary.json.gz'),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),sys.argv[2])
