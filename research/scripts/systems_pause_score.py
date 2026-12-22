"""1022. Compare the coupled pause model with all 732 forecasts and equal-input controls."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_pause as m
from scripts import systems_translation_cell_score as earlier
from scripts import systems_rna_filter_score as prev
from scripts.systems_promoters_issue import inventory, digest
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, contenders

PRIOR = 'b449ae2b1349720522ca335f744b314902c9911ccedd333c9f9d5cbe9924cf45'
EXTRA = tuple('1022.'+k for k in m.MODES if k not in ('zero','half_step','legacy'))
NOMINEE = EXTRA[0]
PRIMARY = tuple(k+'_'+axis for k in ('GSE69822','Weizmann') for axis in ('coding','modeled'))
ABLATIONS = ('731.coupled','1022.fixed','1022.instant','1022.median','1022.shuffle')
SOURCE = m.folder('translation-cell-test')/'scores'
OUT = m.HOME/'scores'
PARTS = ('coding','modeled','other','peers')


def groups(labels,spec):
    assert labels[-len(EXTRA):]==list(EXTRA)
    controls = labels[:87]+[k for k in labels if k.startswith('731.')]
    assert len(controls)==102
    fields = contenders(labels,spec,len(labels)-len(EXTRA),controls,[NOMINEE])
    a,b = np.array([s[:2] for s in spec]).T
    permitted = np.isin(labels,[*controls,*EXTRA[1:]])
    z = fields[NOMINEE]
    z['direct'] = np.flatnonzero(permitted[a]&permitted[b])
    z['direct_single'] = np.intersect1d(z['direct'],z['single'])
    return fields


def decision(records):
    direct = [records[k]['direct'] for k in PRIMARY]
    passed = all(min(r['lower_97_5'],min(r['omissions']))>0 for r in direct)
    attribution = passed and all(records[k][name]['lower_97_5']>0 for k in PRIMARY for name in ABLATIONS)
    return passed,attribution


def approved(lock,issue,assessment):
    m.freeze(lock)
    assert digest(m.HOME/'assessment.sha256')==assessment
    for line in (m.HOME/'assessment.sha256').read_text().splitlines():
        sha,path = line.split('  ')
        assert digest(m.HOME/path)==sha==digest(Path(path).relative_to('repo'))
    assert digest(m.HOME/'issued.json')==issue
    note = json.loads((m.HOME/'issued.json').read_bytes())
    assert note['study']==1022 and note['prior']==m.PRIOR and note['lock']==lock
    assert list(note['modes'])==list(m.MODES)
    for name,pin in note['files'].items():
        assert digest(m.HOME/'issued'/name)==pin
    tab = earlier.verified(SOURCE/'comparisons.json.gz',PRIOR)
    assert tab['study']==732 and tab['plan']==earlier.PLAN and tab['issued']['731']==m.PRIOR
    assert len(tab['files'])==44 and len(tab['coverage'])==36
    return tab


def evaluate(key,series,roster,counts,values,labels,names,fields):
    folder = OUT/key
    folder.mkdir()
    with (folder/'totals.npz').open('xb') as f:
        np.savez_compressed(f,chromosome=roster,series=series,values=values,counts=counts)
    rows = compare(values,counts,names,len(labels),fields,16384,prev.SEED)
    report = dict(genes_by_chromosome=roster,series=series,seed=prev.SEED,
                  totals=digest(folder/'totals.npz'),runs={'16384':rows})
    prev.write_report(folder,report)
    for r in rows[NOMINEE]:
        if r['comparison'] in ('direct','field','731.coupled'):
            print(key,r['comparison'],r['winner'],round(r['gain_pct'],6),flush=True)


def score(tab,part):
    assert part in PARTS
    ref = m.folder('rna-filter-test')/'spec.json'
    assert digest(ref)==earlier.SPEC
    spec_722 = json.loads(ref.read_bytes())
    folders = {k:Path(v) for k,v in spec_722['folders'].items()}
    meta = inventory(folders['622']/'issued',prev.ATLAS,['metadata.npz'])
    with np.load(meta['metadata.npz']) as f:
        genes,chrom = f['genes'],f['chromosome']
        original,clock,store = prev.bank(folders,prev.HISTORICAL)
        masks = prev.partition(genes,original,f)
    old = {k:store[k] for k in prev.benchmarks(store)}
    del store
    times = sorted(clock,key=clock.get)
    extra = earlier.read_models(m.HOME,tab['issued'],genes,times)
    for label in EXTRA:
        with np.load(m.HOME/'issued'/(label.split('.')[1]+'.npz')) as f:
            np.testing.assert_equal(f['genes'],genes)
            np.testing.assert_equal(f['minutes'],times)
            extra[label] = {k:f[k] for k in ('rna','protein')}
    observed = {}
    assert tab['assays']=={'596':prev.RNA,'597':prev.PROTEIN,'602':prev.LATE}
    for key,pin in tab['assays'].items():
        design,hashes = prev.load_design(folders[key],pin)
        if key=='597':
            design = {'protein':design}
        for series,entry in design.items():
            observed[series] = prev.assay(folders[key],series,entry,hashes)
    observed['matched_rna'],observed['matched_protein'] = prev.match_at_day(
        observed['GSE282654'],observed['protein'])
    for kind in ('rna','protein'):
        prev.normal_pressure()
        new = prev.materialize(folders,spec_722['pin'],spec_722['new'],genes,clock,kind)
        new.update(extra)
        labels = [*old,*new]
        previous = tab['models'][kind]
        assert labels==previous+list(EXTRA)
        names,spec = build_field(labels)
        fields = groups(labels,spec)
        slots = earlier.mapping(names,build_field(previous)[0])
        for key in tab['files']:
            source,axis = key.rsplit('_',1)
            if axis!=part or source.endswith('protein')!=(kind=='protein'):
                continue
            prev.normal_pressure()
            print('Reading',key,flush=True)
            series,roster,counts,values = earlier.extend_panel(SOURCE/key,tab,observed,genes,
                original,clock,chrom,masks,old,new,kind,spec,slots,len(previous))
            evaluate(key,series,roster,counts,values,labels,names,fields)
            del values
        del new,names,spec,fields


def collect(tab,issue,assessment):
    files,records,rows = {},{},[]
    models = {k:v+list(EXTRA) for k,v in tab['models'].items()}
    for key in tab['files']:
        folder = OUT/key
        path = folder/'comparisons.json.gz'
        files[key] = digest(path)
        panel = earlier.verified(path,files[key])
        assert panel['seed']==637 and digest(folder/'totals.npz')==panel['totals']
        comparisons = panel['runs']['16384'][NOMINEE]
        records[key] = {r['comparison']:r for r in comparisons}
        assert len(records[key])==len(comparisons) and set(ABLATIONS)<=records[key].keys()
        for row in comparisons:
            omissions = row['omissions']
            rows.append(dict(panel=key,**{k:v for k,v in row.items() if k not in ('omissions','retained')},
                             omission_min=min(omissions),omission_max=max(omissions)))
    passed,attribution = decision(records)
    receipt = dict(study=1022,issued=issue,plan=m.PLAN,assessment=assessment,prior=PRIOR,
                   assays=tab['assays'],models=models,coverage=tab['coverage'],files=files,
                   passed=passed,attribution=attribution)
    with (m.HOME/'summary.csv.gz').open('xb') as f,gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as zipped:
        from io import TextIOWrapper
        with TextIOWrapper(zipped,encoding='utf-8',newline='') as text:
            writer = csv.DictWriter(text,fieldnames=rows[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print('Summary',len(rows),digest(m.HOME/'summary.csv.gz'),flush=True)
    prev.write_report(OUT,receipt)


if __name__=='__main__':
    lock,issue,assessment,*selection = sys.argv[1:]
    tab = approved(lock,issue,assessment)
    if selection:
        score(tab,*selection)
    else:
        collect(tab,issue,assessment)
