"""Paired chromosome comparisons against every previous and current trajectory."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scripts import trajectory1061_issue as fit
from scripts import trajectory1053_score as prior
from scripts.trajectory1053_score import early,old,pulse

ROOT = pulse.HOME/'2026-12-21-trajectory-1053'
SCORES = 'b7eaa4ac5531f1d074856d1b7aa38401077cb4f34c03fca62fcbc6048256d98f'
REVIEW = '3b1adfc6896d9a54594b64e62becf7164fbd1cc77e43a837a08d3a4bd51a4cf5'
SITES = prior.SITES


def inputs():
    # Keep the assessment reader to the four authorized series.
    record = old.read(ROOT/'scores/summary.json.gz',SCORES)
    pulse.check('results/trajectory1053_scores.json.gz',SCORES)
    assert record['issued']==prior.ISSUED
    assert old.read(Path('results/trajectory1053_verification.json'),REVIEW)['score']==SCORES
    earlier = old.read(prior.PRIOR/'scores/summary.json.gz',record['prior'])
    assert earlier['study']==1050 and earlier['issued']==fit.prior.EARLY
    history = old.read(Path('results/systems_pause_scores.json.gz'),early.SCORES)
    assert history['issued']==pulse.PARENT
    genes,minutes,_,_ = pulse.background()
    with np.load(pulse.check(pulse.ATLAS,pulse.CATALOG)) as f:
        meta = {k:f[k] for k in ('genes','chromosome','modeled','pathway_reachable','gpr_reachable')}
    np.testing.assert_array_equal(meta['genes'],genes)
    folders = old.read(old.model.folder('rna-filter-test')/'spec.json',old.SPEC)['folders']
    obs = {}
    for key,pin in [('596',old.historical.RNA),('602',old.historical.LATE)]:
        path = Path(folders[key])
        design,hashes = old.historical.load_design(path,pin)
        for series in (['GSE69822','GSE33538','GSE53405'] if key=='596' else ['GSE14987']):
            obs[series] = old.historical.assay(path,series,design[series],hashes)
    return record,earlier,history,obs,meta,minutes


def roster(labels):
    base = early.competition(labels,[True]*len(labels))[0]
    older = prior.roster(base)[0]
    names,parts = early.build_field(fit.NAMES)
    keep = [0]+[k for k,(i,j,_) in enumerate(parts) if i and j]
    names = [names[i] for i in keep]+older
    assert len(set(names))==len(names) and len(keep)==248
    groups = dict(local=np.arange(1,248),previous=np.arange(248,len(names)),
                  union=np.arange(1,len(names)),transfer=np.arange(248,496),
                  pre1053=np.arange(496,len(names)),parent=np.array([names.index('1022.coupled')]),
                  early=np.array([names.index('1050.erk')]),mixture=np.array([248]))
    return names,[parts[i] for i in keep],groups


def panel(key,root,record,earlier,history,obs,meta,minutes,ledger):
    names,parts,groups = ledger
    info,counts,previous = old.packet(pulse.BASE/'scores'/key,history['files'][key])
    additions = np.load(pulse.check(prior.PRIOR/'scores'/(key+'.npy'),earlier['files'][key]))
    prior_totals = np.load(pulse.check(ROOT/'scores'/(key+'.npy'),record['files'][key]))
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
        x = prior.entries(pred,times,unique,g,ids)
        table = early.measure(x,c,y,counts.shape[1],parts)
        old.near(table[:,13],prior_totals[i,:,13],tol=2.e-8)
        fresh.append(table)
    totals = np.stack(fresh)
    complete = np.concatenate([totals,prior_totals,additions,previous],axis=2)
    assert complete.shape[-1]==len(names)
    nominee = names[0]
    rows = early.compare(complete,counts,names,len(fit.NAMES),{nominee:groups},16384,637)[nominee]
    expected = set(groups)|set(fit.NAMES[1:])|{r['winner'] for r in rows if r['comparison'] in groups}
    assert len(rows)==len(expected) and {r['comparison'] for r in rows}==expected
    return totals,rows


def verify_files(root,pin):
    pulse.check('results/trajectory1061_issued.sha256',pin)
    lines = pulse.check(root/'issued.sha256',pin).read_text().splitlines()
    assert [s.split('  ')[1] for s in lines]==['Kiselev.npz','Weizmann.npz','issue.sha256']
    for line in lines:
        h,name = line.split('  ',1)
        pulse.check(root/name,h)
        if name=='issue.sha256':
            pulse.lock(root,'issue',h)


def passed(panels):
    decision = {}
    for key in ('union','previous','transfer','1061.flat','1061.zero_mean',
                '1061.parent','1061.empirical','1061.self'):
        primary = [panels[panel][key] for panel in early.PRIMARY]
        decision[key] = all(min(r['gain'],r['lower_97_5'],*r['omissions'])>0 for r in primary)
    return decision


def score(root,pin):
    verify_files(root,pin)
    records = inputs()
    ledger = roster(records[2]['models']['rna'])
    scores = root/'scores'
    scores.mkdir()
    panels,files,table = {},{},[]
    for key in SITES:
        totals,rows = panel(key,root,*records,ledger)
        path = scores/(key+'.npy')
        with path.open('xb') as f:
            np.save(f,totals)
        files[key] = pulse.digest(path)
        panels[key] = {r['comparison']:r for r in rows}
        print(key,{k:round(panels[key][k]['gain_pct'],5) for k in
            ['1061.flat','local','transfer','previous','union']},panels[key]['union']['winner'],flush=True)
        for row in rows:
            table.append(dict(panel=key,**{k:v for k,v in row.items() if k not in ('retained','omissions')},
                                worst_omission=min(row['omissions'])))
    with (scores/'comparisons.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=table[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    proof = dict(study=1061,issued=pin,prior=SCORES,panels=panels,files=files,
                 table=pulse.digest(scores/'comparisons.csv'),passed=passed(panels))
    with (scores/'summary.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(proof,allow_nan=False).encode(),mtime=0))
    print(pulse.digest(scores/'summary.json.gz'),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),sys.argv[2])
