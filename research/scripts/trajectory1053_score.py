"""1053. Score the two historical held programs against all previously saved totals."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scripts import early1050_score as early
from scripts import trajectory1053_issue as fit
from scripts.early1050_score import old,pulse

ISSUED = '5efd30540453e26b59e434c6d0f6f5cbb31090aa10d756cabb3a211fd6890774'
PRIOR = pulse.HOME/'2026-12-21-early-1050'
EXTRA = [s+'_'+a for s in fit.RECEIVERS['Weizmann'] for a in ('coding','modeled')]
SITES = [*early.PRIMARY,*EXTRA]


def roster(previous):
    names,parts = early.build_field(fit.NAMES)
    keep = [0]+[k for k,(i,j,_) in enumerate(parts) if i and j]
    names = [names[i] for i in keep]+previous
    assert len(set(names))==len(names)
    groups = dict(local=np.arange(1,len(keep)),previous=np.arange(len(keep),len(names)),
                  union=np.arange(1,len(names)),parent=np.array([names.index('1022.coupled')]),
                  early=np.array([names.index('1050.erk')]))
    return names,[parts[i] for i in keep],groups


def entries(pred,times,clock,g,t):
    slots = np.searchsorted(times,clock)
    np.testing.assert_array_equal(np.asarray(times)[slots],clock)
    return pred[:,g,slots[t]]


def passed(histories):
    primary = [histories[panel] for panel in early.PRIMARY]
    lead = all(min(r['union']['gain'],r['union']['lower_97_5'],*r['union']['omissions'])>0 for r in primary)
    return lead,lead and all(r['1053.'+k]['lower_97_5']>0 for r in primary
                             for k in ('zero_mean','parent','empirical'))


def panel(key,root,earlier,history,obs,meta,minutes,roster):
    names,parts,groups = roster
    info,counts,previous = old.packet(pulse.BASE/'scores'/key,history['files'][key])
    additions = np.load(pulse.check(PRIOR/'scores'/(key+'.npy'),earlier['files'][key]))
    source,axis = key.rsplit('_',1)
    lab = 'Kiselev' if source=='GSE69822' else 'Weizmann'
    with np.load(root/(lab+'.npz')) as f:
        np.testing.assert_array_equal(f['genes'],meta['genes'])
        np.testing.assert_array_equal(f['sources'],fit.sources(lab))
        np.testing.assert_array_equal(f['models'],fit.NAMES)
        pred,times = f['predictions'],f['minutes']
    fresh = []
    for i,series in enumerate(info['series']):
        assert series in fit.RECEIVERS[lab]
        coverage,g,t,c,y = old.align(meta,minutes,obs[series],axis,info['genes_by_chromosome'])
        assert coverage==history['coverage'][series+'_'+axis]
        np.testing.assert_array_equal(np.bincount(c,minlength=counts.shape[1]),counts[i])
        unique,ids = np.unique(minutes[t],return_inverse=True)
        x = entries(pred,times,unique,g,ids)
        table = early.measure(x,c,y,counts.shape[1],parts)
        old.near(table[:,13],previous[i,:,names.index('zero')-len(parts)-141],tol=2.e-8)
        fresh.append(table)
    totals = np.stack(fresh)
    complete = np.concatenate([totals,additions,previous],axis=2)
    assert complete.shape[-1]==len(names)
    nominee = names[0]
    rows = early.compare(complete,counts,names,len(fit.NAMES),{nominee:groups},16384,637)[nominee]
    expected = set(groups)|set(fit.NAMES[1:])|{r['winner'] for r in rows if r['comparison'] in groups}
    assert len(rows)==len(expected) and {r['comparison'] for r in rows}==expected
    return totals,rows


def verify_files(root):
    pulse.check('results/trajectory1053_issued.sha256',ISSUED)
    for line in pulse.check(root/'issued.sha256',ISSUED).read_text().splitlines():
        h,name = line.split('  ',1)
        pulse.check(root/name,h)
        if name=='issue.sha256':
            pulse.lock(root,'issue',h)


def score(root,lock,prior):
    pulse.lock(root,'score',lock)
    verify_files(root)
    pulse.check('results/early1050_scores.json.gz',prior)
    earlier = old.read(PRIOR/'scores/summary.json.gz',prior)
    history,obs,meta,minutes,*_ = early.inputs(PRIOR)
    assert earlier['study']==1050 and earlier['issued']==fit.EARLY
    names,_,_ = early.competition(history['models']['rna'],[True]*len(history['models']['rna']))
    ledger = roster(names)
    scores = root/'scores'
    scores.mkdir()
    panels,files,records = {},{},[]
    for key in SITES:
        totals,rows = panel(key,root,earlier,history,obs,meta,minutes,ledger)
        path = scores/(key+'.npy')
        with path.open('xb') as f:
            np.save(f,totals)
        files[key] = pulse.digest(path)
        panels[key] = {r['comparison']:r for r in rows}
        print(key,{k:round(panels[key][k]['gain_pct'],5) for k in ['1053.flat','local','previous','union']},
              panels[key]['union']['winner'],flush=True)
        for row in rows:
            records.append(dict(panel=key,**{k:v for k,v in row.items() if k not in ('retained','omissions')},
                                worst_omission=min(row['omissions'])))
    with (scores/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    lead,bio = passed(panels)
    proof = dict(study=1053,lock=lock,issued=ISSUED,prior=prior,panels=panels,files=files,
                 table=pulse.digest(scores/'comparisons.csv'),passed=lead,attribution=bio)
    with (scores/'summary.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(proof,allow_nan=False).encode(),mtime=0))
    print(pulse.digest(scores/'summary.json.gz'),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),*sys.argv[2:])
