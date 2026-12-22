"""Additional descriptive comparisons after seeing which controls won at each site."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts.trajectory1061_verify import controls,old,pulse,early
from vhcell.systems_source_field import summary


def versus_flat(totals,counts,names,flat):
    draws = old.draws(counts,16384,637)
    tab = totals.reshape(-1,len(names))
    losses = draws@tab
    direct = np.mean(totals.sum(1)/counts.sum(1)[:,None],axis=0)
    old.near(losses[0],direct)
    return {name:summary(name,names[flat],names[flat],1,losses[:,i],losses[:,flat],16384)
            for i,name in enumerate(names) if i!=flat}


def main(root):
    pin = 'a2582c8b72f8cec63812353c56bcad753110fe2a06f86dff76360dce241b4ca5'
    record = old.read(root/'scores/summary.json.gz',pin)
    history = old.read(Path('results/systems_pause_scores.json.gz'),early.SCORES)
    labels,_ = controls()
    panels = {}
    for key,h in record['files'].items():
        totals = np.load(pulse.check(root/'scores'/(key+'.npy'),h))
        _,counts,previous = old.packet(pulse.BASE/'scores'/key,history['files'][key])
        del previous
        panels[key] = versus_flat(totals,counts,labels,13)
        assert len(panels[key])==247
        primary = record['panels'][key]['1061.flat']
        for field in ('loss','gain','gain_pct','omissions','lower_97_5','upper_97_5'):
            old.near(panels[key][labels[0]][field],primary[field])
        row = panels[key]['50%:1061.linear+1061.flat']
        print(key,row['gain_pct'],row['lower_pct_97_5'],row['upper_pct_97_5'],min(row['omissions']))
    positive = [k for k in panels[early.PRIMARY[0]] if all(
        min(panels[p][k]['lower_97_5'],*panels[p][k]['omissions'])>0 for p in early.PRIMARY)]
    print('All four primary panels, unadjusted exploratory intervals',len(positive))
    with (root/'flat.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(score=pin,posthoc=True,panels=panels,
            positive=positive),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main(Path(sys.argv[1]))
