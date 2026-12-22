"""Reconcile new series with the prior metadata register and file identities."""
import csv
import json
from pathlib import Path
import re
import sys
from scripts.protein1107 import ASSIGNED,sha


def overlaps(sid,entries):
    def keys(v):
        return dict(sample={s['accession'] for s in v['samples']},project={v['bioproject']}-{''},
                    publication=set(v['pubmedids'])-{'','0'})
    current=keys(entries[sid])
    hits={}
    for k,v in sorted(entries.items()):
        if k==sid:
            continue
        other=keys(v)
        match=[key for key,ids in current.items() if ids & other[key]]
        if match:
            hits[k]=match
    return hits


def merge(root,earlier):
    catalog=root/'catalog'
    old=earlier/'catalog'
    with Path('results/protein1085_index.csv').open() as f:
        baseline={v['series'] for v in csv.DictReader(f)}
    query=json.loads((catalog/'expanded_search.json').read_bytes())
    initial=query['response']['esearchresult']
    assert len(set(initial['idlist']))==int(initial['count'])
    exposure=set((old/'prior_ids.txt').read_text().split())
    entries={}
    for path in [*old.glob('geo_[0-9]*.json'),*catalog.glob('expanded_[0-9]*.json')]:
        summary=json.loads(path.read_bytes())
        for key,v in summary.get('response',summary)['result'].items():
            if key!='uids':
                assert v['accession'] not in entries
                entries[v['accession']]=v
    assert {str(v['uid']) for v in entries.values()}>=set(initial['idlist'])
    candidates={}
    for sid in sorted(ASSIGNED):
        v=entries[sid]
        design=catalog/(sid+'_design.txt')
        text=design.read_text()
        assert '^SERIES = '+sid in text
        ids=re.findall('!Series_sample_id = (GSM[0-9]+)',text)
        assert sorted(ids)==sorted(s['accession'] for s in v['samples'])
        assert sid not in exposure
        protocol=json.loads((catalog/(sid+'_protocol.json')).read_bytes())
        pref=f'https://ftp.ncbi.nlm.nih.gov/geo/series/{sid[:-3]}nnn/{sid}/suppl/'
        candidates[sid]=dict(project=v['bioproject'],publications=v['pubmedids'],
                             laboratory=re.search('!Series_contact_institute = (.+)',text)[1],
                             previously_indexed=sid in baseline,prior_reference=sid in exposure,
                             related=overlaps(sid,entries),geo_samples=len(ids),protocol=protocol['source'],
                             catalog='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+sid,
                             inventory=pref,design_hash=sha(design))
    return dict(search=query['url'],hits=len(initial['idlist']),additional=len(set(entries)-baseline),
                combined=len(entries),studies=candidates)


if __name__=='__main__':
    print(json.dumps(merge(*map(Path,sys.argv[1:])),indent=2))
