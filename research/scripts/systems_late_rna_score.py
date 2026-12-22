"""Study 723. Evaluate transfer to genes outside the 718b exonic probe roster."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_rna_filter_score as prior
from vhcell.systems_field import build_field, losses
from vhcell.systems_source_field import contenders

PLAN = '68d117d26ff128da54b9677f811b96f805c3e25134df0e3eea137694c0c76172'
LATE = 'f9a471854c3b94e46e389e5de4440287b0b22987e2f2452974cc3b3e693d0425'
PARENT = '7da63d57d5ae8d654ee5b4474c5145e171b9de1bad3c5cb4d6cd59cede6a7ba7'
NEW = tuple('720.late_'+k for k in ('masked','natural','no_nuclear','no_waters','no_exons',
    'permuted','ridge','trees','exon_hold','waters_hold','zero'))
MODEL = NEW[0]
PRIVILEGED = '720.late_waters_full'


def competitors(labels,spec):
    if len(labels)!=279 or tuple(labels[-11:])!=NEW or PRIVILEGED in labels:
        raise ValueError('Wrong late RNA field')
    controls = {k for k in labels if k=='zero' or k.startswith(('701.','721.')) or
                (k.startswith('719.') and k.split('_')[-1] in ('linear','equal','free','direct'))}
    groups = contenders(labels,spec,268,controls|set(NEW[-5:]),(MODEL,))
    groups[MODEL]['same_source'] = np.array([i for i,(l,r,_) in enumerate(spec) if min(l,r)>268])
    return groups


def attach(labels):
    """Keep the privileged reference as a lone fixed contrast, outside every contest."""
    names,spec = build_field(labels)
    groups = competitors(labels,spec)
    k = len(labels)
    for name,ids in groups[MODEL].items():
        groups[MODEL][name] = ids+(ids>=k)
    names.insert(k,PRIVILEGED)
    spec.insert(k,(k,k,1.))
    return (names,spec),groups


def partitions(fields,genes,chrom,modeled):
    np.testing.assert_array_equal(fields['genes'],genes)
    np.testing.assert_array_equal(fields['chromosome'],chrom)
    present,early = fields['exon'],fields['waters']
    if any(v.shape!=genes.shape or v.dtype!=bool for v in (present,early)):
        raise ValueError('Malformed early support')
    return dict(missing=~present,coding=np.ones(len(genes),bool),modeled=modeled,present=present,
                neither=~present&~early,waters_only=~present&early)


def at(observation,minute):
    ids,clock,y = observation
    selected = clock==minute
    if selected.sum()!=1:
        raise ValueError('Expected exactly one requested time')
    return ids,clock[selected],y[:,selected]


def read(fields,genes,clock,privileged):
    labels = [PRIVILEGED] if privileged else list(NEW)
    np.testing.assert_array_equal(fields['genes'],genes)
    np.testing.assert_array_equal(fields['minutes'],clock)
    np.testing.assert_array_equal(fields['names'],[k.split('.')[1] for k in labels])
    curve = fields['rna']
    if (curve.shape!=(len(labels),len(clock),len(genes)) or curve[:,0].any()
            or not np.isfinite(curve).all()):
        raise ValueError('Invalid late predictions')
    return {k:{'rna':v} for k,v in zip(labels,curve,strict=True)}


def late_methods(folder,ordinary,full,genes,chrom,clock,modeled):
    bank = {}
    for privileged,pin in enumerate((ordinary,full)):
        tag = 'privileged' if privileged else 'issued'
        doc = folder/(tag+'.json')
        if prior.digest(doc)!=pin:
            raise ValueError('Unexpected late forecast')
        record = json.loads(doc.read_bytes())
        if record['study']!=720 or record['plan']!=LATE:
            raise ValueError('Wrong model')
        for k,v in record['files'].items():
            if prior.digest(folder/k)!=v:
                raise ValueError('Changed late input')
        if privileged:
            if record['ordinary']!=ordinary or set(record['files'])!={'privileged.npz'}:
                raise ValueError('Wrong privileged control')
        elif (record['nominee']!='late_masked' or set(record['files'])!={'forecasts.npz','support.npz'}
              or record['wide']!='c8aef4ded3992fa7aadbc75e151fa9bc030205db67333cf9684020f6a2f75d0e'):
            raise ValueError('Wrong ordinary forecast')
        path = folder/('privileged.npz' if privileged else 'forecasts.npz')
        with np.load(path) as f:
            bank.update(read(f,genes,clock,privileged))
    with np.load(folder/'support.npz') as f:
        masks = partitions(f,genes,chrom,modeled)
    if masks['present'].sum()!=8230:
        raise ValueError('Incorrect wide coverage')
    return bank,masks

def run(dest,ordinary,full):
    root = dest.parent
    parent = root/'2026-12-18-systems-rna-filter-test/spec.json'
    if (prior.digest(prior.REPO/'docs/repeat_systems_late_rna_test_plan.md')!=PLAN
            or prior.digest(parent)!=PARENT):
        raise ValueError('Wrong protocol')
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
    late,masks = late_methods(root/'2026-12-18-systems-late-rna/issued',ordinary,full,genes,chrom,
                              sorted(clock,key=clock.get),modeled)
    current = prior.materialize(folders,spec['pin'],spec['new'],genes,clock,'rna')
    if list(current)[-62:]!=prior.appended('rna'):
        raise ValueError('Incorrect 722 field')
    new = {**current,**late}
    labels = [*old,*new]
    field,groups = attach(labels[:-1])
    if labels[-1]!=PRIVILEGED:
        raise ValueError('Missing fixed reference')
    observed = {}
    for n,key in [('596',prior.RNA),('602',prior.LATE)]:
        design,hashes = prior.load_design(folders[n],key)
        for series,entry in design.items():
            if series in ('GSE69822','GSE152409','GSE282654'):
                observed[series] = prior.assay(folders[n],series,entry,hashes)
    if len(observed)!=3:
        raise ValueError('Wrong target programs')
    out = dest/'scores'
    out.mkdir()
    report = dict(study=723,plan=PLAN,ordinary=ordinary,privileged=full,prior=PARENT,labels=labels,
                  coverage={},files={},skipped={})
    def save(name,series,blocks):
        if not all(r is not None for r in blocks):
            report['skipped'][name] = 'Insufficient observed chromosome groups in a component'
            return
        report['files'][name] = prior.assess(out,name,series,blocks,labels,field,groups)
    def single(series,panel,minute=None):
        prior.normal_pressure()
        name = series+('_'+str(minute) if minute is not None else '')+'_'+panel
        observation = observed[series] if minute is None else at(observed[series],minute)
        y,p,c = prior.panels(observation,genes,original,clock,chrom,old,new,'rna',
                             {panel:masks[panel]})[panel]
        roster = sorted(set(c[np.isfinite(y).any(1)]))
        report['coverage'][name] = dict(assigned=len(c),measured=int(np.isfinite(y).any(1).sum()),
            observations=int(np.isfinite(y).sum()),minutes=observation[1].tolist())
        item = (roster,*losses(y,p,c,roster,field[1])) if len(roster)>1 else None
        del p,y,c
        save(name,[series],[item])
        return item
    for panel in masks:
        sites = ['GSE152409','GSE282654']
        blocks = [single(key,panel) for key in sites]
        save('OHSU_'+panel,sites,blocks)
        del blocks
    for panel in ('missing','coding'):
        for minute in (1440,2880):
            single('GSE152409',panel,minute)
    for panel in masks:
        single('GSE69822',panel)
    if len(report['files'])+len(report['skipped'])!=28:
        raise ValueError('Incomplete series')
    prior.write_report(out,report)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
