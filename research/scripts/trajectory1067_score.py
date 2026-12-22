"""1067. Compare source linkage to the complete matched trajectory history."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scripts import trajectory1067_issue as fit
from scripts import trajectory1065_score as prior
from scripts.trajectory1065_score import old
from scripts.trajectory1061_score import pulse,early

ISSUE = '5329a7fe852e7fac000af8f7d39d5d691ba3d76a60ff3b7de63bfefd45d5f5f2'
PARENT = '020fb56e7d2a6a4f54a6915e54f73c461600c7f4a69484270aa732997252328d'
REVIEW = 'e1fbfd932cbf8fb460ef4278cb034939dd8ed844ce23e533ed505995f8c98e66'
BEFORE = pulse.HOME/'2026-12-21-trajectory-1065'


def roster(previous):
    labels,spec = early.build_field(fit.NAMES)
    ids = [0]+[k for k,(i,j,_) in enumerate(spec) if i*j>0]
    names = [labels[i] for i in ids]+previous
    assert len(set(names))==len(names) and len(ids)==248
    fields = dict(local=np.arange(1,248),previous=np.arange(248,992),transfer=np.arange(1,992),
                  wider=np.arange(1,len(names)),calibrated=np.array([248]),shared=np.array([496]))
    return names,[spec[i] for i in ids],fields


def decision(panels):
    def passes(key):
        return all(min(r['gain'],r['lower_97_5'],*r['omissions'])>0 for r in
                   (panels[k][key] for k in early.PRIMARY))
    ok = passes('transfer')
    return ok,passes('wider'),ok and all(passes('1067.'+k) for k in ['fallback','magnitude','sign'])


def inputs(root):
    pulse.check('results/trajectory1067_issued.sha256',ISSUE)
    for line in pulse.check(root/'issued.sha256',ISSUE).read_text().splitlines():
        h,name = line.split('  ',1)
        pulse.check(root/name,h)
        if name=='issue.sha256':
            pulse.lock(root,'issue',h)
    pulse.check('docs/trajectory1067_plan.md',fit.PLAN)
    pulse.check('results/trajectory1065_scores.json.gz',PARENT)
    pulse.check('results/trajectory1065_verification.json',REVIEW)
    reference = old.old.read(BEFORE/'scores/summary.json.gz',PARENT)
    assert reference['prior']==prior.PARENT
    return (reference,*prior.inputs(BEFORE))


def history_tables(key,reference,*older):
    info,counts,past = prior.history_tables(key,*older)
    table = np.load(pulse.check(BEFORE/'scores'/(key+'.npy'),reference['files'][key]))
    return info,counts,[table,*past]


def panel(root,key,ledger,reference,prior_record,record,earlier,history,obs,meta,minutes):
    names,parts,groups = ledger
    info,counts,past = history_tables(key,reference,prior_record,record,earlier,history)
    lab = 'Kiselev' if key.startswith('GSE69822') else 'Weizmann'
    with np.load(root/(lab+'.npz')) as f:
        np.testing.assert_array_equal(f['genes'],meta['genes'])
        np.testing.assert_array_equal(f['models'],fit.NAMES)
        np.testing.assert_array_equal(f['sources'],fit.sources(lab))
        pred,times = f['predictions'],f['minutes']
    totals = []
    for i,series in enumerate(info['series']):
        assert series in fit.prior.old.RECEIVERS[lab]
        cov,g,t,c,y = old.old.align(meta,minutes,obs[series],key.rsplit('_',1)[1],info['genes_by_chromosome'])
        assert cov==history['coverage'][series+'_'+key.rsplit('_',1)[1]]
        np.testing.assert_array_equal(np.bincount(c,minlength=counts.shape[1]),counts[i])
        clock,ids = np.unique(minutes[t],return_inverse=True)
        x = old.prior.entries(pred,times,clock,g,ids)
        value = early.measure(x,c,y,counts.shape[1],parts)
        # Both reused baselines must reproduce the archived chromosome errors.
        old.old.near(value[:,[10,13]],past[0][i][:,[10,13]],tol=2.e-8)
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
    ledger = roster(prior.roster(old.roster(base[4]['models']['rna'])[0])[0])
    assert ledger[0][248]=='1065.calibrated' and ledger[0][496]=='1061.shared'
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
                  ['1067.flat','1067.fallback','calibrated','transfer','wider']},panels[key]['transfer']['winner'],flush=True)
        for row in rows:
            table.append(dict(panel=key,**{k:v for k,v in row.items() if k not in ('retained','omissions')},
                              worst_omission=min(row['omissions'])))
    with (dest/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=table[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    ok,wide,bio = decision(panels)
    proof = dict(study=1067,issued=ISSUE,lock=lock,prior=PARENT,panels=panels,files=files,
                 table=pulse.digest(dest/'comparisons.csv'),passed=ok,wider=wide,attribution=bio)
    with (dest/'summary.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(proof,allow_nan=False).encode(),mtime=0))
    print(pulse.digest(dest/'summary.json.gz'),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),sys.argv[2])
