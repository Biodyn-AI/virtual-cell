"""Descriptive 729 addendum for genes missing both exonic and intronic probes."""
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_late_rna_score as base
from scripts import systems_rna_filter_score as prior
from vhcell.systems_field import losses

PLAN = '93f3ec30a87b3c92885a23313afcc739c628c80ecb6e178e4b425f30280d2159'
ORDINARY = 'ae65ae9a06b2bcafa3fff7763eabdda0421627804732882fe8595fec8060792c'
FULL = '7c970511216caa0f55dac4d58b3fdc0b292fc9b97e73d31a0b0c6dff41a7fb59'
HARVESTS = 'c8aef4ded3992fa7aadbc75e151fa9bc030205db67333cf9684020f6a2f75d0e'


def subset(genes,fields,retained):
    np.testing.assert_array_equal(fields['genes'],genes)
    np.testing.assert_array_equal(fields['exon'],retained[0]>=4)
    np.testing.assert_array_equal(fields['intron'],retained[1]>=4)
    return ~fields['exon']&~fields['intron']


def run(dest):
    root = dest.parent
    parent = root/'2026-12-18-systems-rna-filter-test/spec.json'
    if prior.digest(dest/'plan.md')!=PLAN or prior.digest(parent)!=base.PARENT:
        raise ValueError('Changed registration')
    prior.normal_pressure()
    spec = json.loads(parent.read_bytes())
    folders = {k:Path(v) for k,v in spec['folders'].items()}
    original,clock,store = prior.bank(folders,prior.HISTORICAL)
    old = {k:store[k] for k in prior.benchmarks(store)}
    del store
    metadata = prior.inventory(folders['622']/'issued',prior.ATLAS,['metadata.npz'])
    with np.load(metadata['metadata.npz']) as meta:
        genes,chrom = meta['genes'],meta['chromosome']
        modeled = prior.partition(genes,original,meta)['modeled']
    source = root/'2026-12-18-systems-late-rna/issued'
    late,_ = base.late_methods(source,ORDINARY,FULL,genes,chrom,sorted(clock,key=clock.get),modeled)
    wide = prior.inventory(root/'2026-12-18-systems-harvests-wide/issued',HARVESTS,['harvests.npz'])
    with np.load(wide['harvests.npz']) as packet,np.load(source/'support.npz') as roles:
        np.testing.assert_array_equal(genes,packet['genes'])
        absent = subset(genes,roles,packet['retained'])
    if absent.sum()!=10307:
        raise ValueError('Wrong source roster')
    new = prior.materialize(folders,spec['pin'],spec['new'],genes,clock,'rna')
    new.update(late)
    labels = [*old,*new]
    field,groups = base.attach(labels[:-1])
    out = dest/'scores'
    out.mkdir()
    report = dict(study=729,plan=PLAN,ordinary=ORDINARY,privileged=FULL,prior=base.PARENT,
                  labels=labels,absent=int(absent.sum()),coverage={},files={},skipped={})
    pooled = []
    sites = ['GSE152409','GSE282654']
    def write(name,series,blocks):
        if any(b is None for b in blocks):
            report['skipped'][name] = 'Insufficient chromosomes'
        else:
            report['files'][name] = prior.assess(out,name,series,blocks,labels,field,groups)
    for key in [*sites,'GSE69822']:
        n,source_pin = ('602',prior.LATE) if key in sites else ('596',prior.RNA)
        design,hashes = prior.load_design(folders[n],source_pin)
        obs = prior.assay(folders[n],key,design[key],hashes)
        for t in ((None,1440,2880) if key==sites[0] else (None,)):
            prior.normal_pressure()
            name = key if t is None else key+'_'+str(t)
            measure = obs if t is None else base.at(obs,t)
            y,p,c = prior.panels(measure,genes,original,clock,chrom,old,new,'rna',{'absent':absent})['absent']
            active = np.isfinite(y).any(1)
            roster = sorted(set(c[active]))
            report['coverage'][name] = dict(assigned=len(c),measured=int(active.sum()),
                missing=int(absent.sum()-active.sum()),observations=int(np.isfinite(y).sum()))
            block = (roster,*losses(y,p,c,roster,field[1])) if len(roster)>1 else None
            del p,y,c
            write(name,[key],[block])
            if t is None and key in sites:
                pooled.append(block)
    write('OHSU',sites,pooled)
    prior.write_report(out,report)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
