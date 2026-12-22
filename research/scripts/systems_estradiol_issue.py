"""Issue external nascent RNA priors. No polysome target layouts or responses."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

from scripts.systems_cell_issue import REPO, digest
from vhcell.systems_estradiol import transcripts, aggregate, build, signals

PLAN = 'c9796731ac4770740017c35878634e64a832843ec5d45a30ac9bd766324b5279'
SOURCES = {
    'hah':('GSE27463_RefSeq.all.tsv.gz','5c3aa314971316b27fdec45b92d4259450ee6d4b96555f208fb853044df2a447'),
    'wang':('GSE99508_analyzeRNA_SX_rpkm.txt.gz','a5d90a97c6ecdc789ed96005832dd65b5f05fed16db095b0ccd914de5b975be6'),
}
PRIORS = {
    'axis':('2026-12-18-systems-atlas/issued/metadata.npz',
            '28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264'),
    'stability':('2026-12-18-systems-stability/issued_v2/stability.npz',
                 '4381cbf1a76a4ee1362edfd187101db7da97ae560b594def99ab42b1c445247e'),
    'loading':('2026-12-18-systems-polysomes/issued/diagnostics.npz',
               '6b8afb397464fbc772e32bf6051ed120e0b8a5a10c036fc71d81b4f25b8be5ac'),
    'axis688':('2026-12-18-systems-polysomes/issued/forecast.npz',
               '34513585f0d8f0a2e3597b10d4e57416ada0afa4a6e8675c5a2f1b16c497685c'),
}
CODE = ('scripts/systems_cell_issue.py','scripts/systems_estradiol_issue.py',
        'src/vhcell/systems_elongation.py','src/vhcell/systems_estradiol.py')


def checked(path,pin):
    if digest(path)!=pin:
        raise ValueError(f'Unexpected checksum for {path.name}')
    return path


def physiology(hah,wang,atlas,mcf):
    span = np.where(np.isfinite(atlas)&(atlas>0),atlas,16000.)
    span = np.where(hah>0,hah,np.where(wang>0,wang,span))
    measured = (mcf>=15)&(mcf<=1440)
    return span,np.where(measured,mcf,240.),measured


def conservation(d):
    mass = d['M']-d['Y']-(1.-d['basal_young'])*d['A']
    capacity = d['free']*(.25+.75*np.average(d['A'],weights=d['loading']))-1.
    errors = dict(mass=float(np.max(np.abs(mass))),capacity=float(np.max(np.abs(capacity))))
    if (max(errors.values())>1e-12 or min(d[k].min() for k in ('A','P','M','Y','free','probability'))<=0
            or d['probability'].max()>1.):
        raise ValueError('Conservation or positivity check failed')
    return errors


def issue(folder):
    checked(folder/'plan.md',PLAN)
    priors = {k:checked(folder.parent/p,h) for k,(p,h) in PRIORS.items()}
    with (np.load(priors['axis']) as axis, np.load(priors['stability']) as stable,
          np.load(priors['axis688']) as translation,np.load(priors['loading']) as ribosomes):
        genes = axis['genes']
        if len(set(genes))!=19301 or len(genes)!=19301 or stable['sources'][0]!='MCF7':
            raise ValueError('Roster or cell type changed')
        np.testing.assert_array_equal(genes,stable['genes'])
        np.testing.assert_array_equal(genes,translation['genes'])
        source = {}
        for study,(path,pin) in SOURCES.items():
            with gzip.open(checked(folder/'source'/path,pin),'rt') as f:
                records = list(transcripts(f,study))
            source[study] = aggregate(records,genes,axis['chromosome'],stable['ambiguous'])
        h,w = source.values()
        span,half,measured = physiology(h['span'],w['span'],axis['span_bp'],stable['standardized_min'][:,0])
        d = build(h['values'],w['values'],span,half,ribosomes['loading'])
        d.update(measured_lifetime=measured,hah_span=h['span'],wang_span=w['span'])
    checks = conservation(d)
    common = d['hah_support']&d['wang_support']
    left,right = d['hah40'][common],d['wang40'][common]
    report = dict(study=704,plan=PLAN,genes=len(genes),names=list(d),
                  inputs={k:v[1] for k,v in {**SOURCES,**PRIORS}.items()},
                  code={k:digest(REPO/k) for k in CODE},checks=checks,
                  offsets={k:signals(v['values'])['offset'] for k,v in source.items()},
                  counts={k:v['counts'] for k,v in source.items()},measured=int(measured.sum()),
                  both=int(common.sum()),either=int((d['hah_support']|d['wang_support']).sum()),
                  pearson=float(np.corrcoef(left,right)[0,1]),spearman=float(spearmanr(left,right).statistic),
                  replicate=float(spearmanr(d['wang1'][d['wang_support']],d['wang2'][d['wang_support']]).statistic),
                  free=float(d['free'][0]),effect={k:dict(pct=np.percentile(d[k],[0,5,50,95,100]).tolist(),
                      changed=int((abs(d[k])>.01).sum())) for k in
                      'recruitment immediate unconstrained fast slow no_transit fixed_lifetime hah_only wang_only half double total eligible'.split()})
    out = folder/'issued'
    out.mkdir()
    with (out/'ids.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['genes','hah','wang'])
        writer.writerows(zip(genes,h['ids'],w['ids'],strict=True))
    np.savez_compressed(out/'forecast.npz',genes=genes,names=np.array(list(d)),forecast=np.column_stack(list(d.values())))
    report['files'] = {k:digest(out/k) for k in ('forecast.npz','ids.csv')}
    path = out/'issued.json'
    path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(report['counts'],report['both'],report['spearman'],report['effect']['recruitment'])
    print('Issued',digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]))
