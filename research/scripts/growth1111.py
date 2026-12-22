"""Audit dose coordinates only. No acquisition, outcome or control readings."""
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import pandas as pd


PIN = 'bee63e06c0577ce5f254280ebbfd913a23190eb50044dff431f8bc8b53713bec'
FIELDS = ['date','curveid','experiment_type','cell_line','compound1','compound2',
          'logdose','compound2logdose','ORF_condition','XPR_condition']


def grid(interior, first, second):
    # Does any 3x3 rectangle exist? Avoid choosing any particular doses.
    rows = defaultdict(set)
    for x,y in interior:
        rows[x].add(y)
    cols = set.union(*rows.values())
    def rectangle(a,b):
        return any(len(b.intersection(*(rows[x] for x in t))) >= 3 for t in combinations(a,3))
    return dict(shape=f'{len(rows)}x{len(cols)}', positive_complete=all(v == cols for v in rows.values()),
                positive_3x3=rectangle(rows,cols), first_margin=len(first.intersection(rows)) >= 3,
                second_margin=len(second.intersection(cols)) >= 3,
                matched_3x3=rectangle(first.intersection(rows),second.intersection(cols)))


def summarize(reports):
    keys = ('positive_complete','positive_3x3','first_margin','second_margin','matched_3x3')
    return dict(groups=len(reports), shapes=Counter(r['shape'] for r in reports),
                **{k:sum(r[k] for r in reports) for k in keys})


def resistance(path):
    frame = pd.read_csv(path, usecols=FIELDS, dtype=str, keep_default_na=False)
    subset = frame[frame.experiment_type == 'combinations']
    assert subset.ORF_condition.nunique() == subset.XPR_condition.nunique() == 1
    assert (subset.logdose != 'NA').all()
    singles = defaultdict(set)
    designs = defaultdict(list)
    ambiguous = 0
    for r in subset.itertuples():
        context = r.cell_line,r.date
        if r.compound2 == 'NA':
            assert r.compound2logdose == 'NA'
            singles[context,r.compound1].add(r.logdose)
        elif r.compound2logdose == 'NA':
            ambiguous += 1
        else:
            designs[context,r.compound1,r.compound2].append((r.logdose,r.compound2logdose))
    reports = [grid(rows,singles[c,a],singles[c,b]) for (c,a,b),rows in designs.items()]
    return dict(arms=frame.experiment_type.value_counts().to_dict(), lines=subset.cell_line.nunique(),
                dates=subset.date.nunique(), curves=subset.curveid.nunique(),
                primary_alone=int((subset.compound2 == 'NA').sum()), ambiguous=ambiguous,
                dual=sum(map(len,designs.values())), pairs=len({(a,b) for c,a,b in designs}),
                shared_roles=len(set(subset.compound1) & set(subset.compound2)),
                plate_identifier=False, by_line_date_pair=summarize(reports))


def projection(raw, strings, allowed):
    # Only request explicit coordinates. Never expand arbitrary cells or formulas.
    values = {}
    pattern = rb'<c r="(' + '|'.join(sorted(allowed)).encode() + rb')"([^>]*)><v>([^<>]+)</v>'
    for key,attrs,token in re.findall(pattern, raw):
        values[key.decode()] = strings[int(token)] if b't="s"' in attrs else token.decode()
    return values


def axes(path):
    with ZipFile(path) as archive:
        raw = archive.read('xl/worksheets/sheet1.xml')
        strings = [''.join(x.itertext()) for x in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
    if path.name.startswith('INT-NA'):
        # Matrix format. The seven dose headers frame a seven-by-seven body.
        # Test layout by cell addresses only. The numeric body stays opaque.
        refs = set(x.decode() for x in re.findall(rb'<c r="([A-Z]+[0-9]+)"', raw))
        for start in (1,14,27,40):
            labels = [c+str(i) for i in range(start,start+3) for c in 'AB']
            row = ['A'+str(i) for i in range(start+4,start+11)]
            col = [c+str(start+3) for c in 'BCDEFGH']
            meta = projection(raw,strings,set(labels+row+col))
            assert [meta[k] for k in labels[::2]] == ['Drug1:', 'Drug2:', 'ConcUnit:']
            assert meta[labels[3]] == 'Simvastatin' and meta[labels[5]] == 'µM'
            assert all(c+r[1:] in refs for c in 'BCDEFGH' for r in row)
            yield meta[labels[1]], list(product([Decimal(meta[k]) for k in row],
                                              [Decimal(meta[k]) for k in col]))
    else:
        expected = ['PairIndex','Drug1','Drug2','Conc1','Conc2','Response','ConcUnit']
        header = [x+'1' for x in 'ABCDEFG']
        assert projection(raw,strings,set(header)) == dict(zip(header,expected))
        groups = defaultdict(list)
        for tag in raw.split(b'</row>')[1:]:
            m = re.search(rb'<row r="([0-9]+)"', tag)
            if not m:
                continue
            row = m[1].decode()
            meta = projection(tag,strings,{c+row for c in 'ABCDEG'})
            if not meta:
                continue
            idx,a,b,x,y,unit = [meta[c+row] for c in 'ABCDEG']
            assert b == 'Simvastatin' and unit == 'µM'
            groups[idx,a].append((Decimal(x),Decimal(y)))
        for (_,drug),rows in groups.items():
            yield drug,rows


def shared_coordinates(shared, subset, swap=False):
    intersections = []
    for (line,drug),groups in sorted(shared.items()):
        assert len(groups) == 3
        axes = [groups[s][::-1] if swap and s=='INT-NA' else groups[s] for s in subset]
        first,second = [len(set.intersection(*axis)) for axis in zip(*axes)]
        intersections.append(dict(line=line,partner=drug,first=first,second=second))
    return dict(records=intersections, eligible=sum(min(r['first'],r['second'])>=3 for r in intersections))


def ring(paths):
    sites = defaultdict(list)
    shared = defaultdict(dict)
    for path in paths:
        site = path.name.split('_')[0]
        line, = [v for v in ('PANC1','MIAPACA2','BXPC3') if v in path.name.upper()]
        for drug, rows in axes(path):
            points = {(x,y) for x,y in rows if x>0 and y>0}
            a = {x for x,y in rows if y==0 and x>0}
            b = {y for x,y in rows if x==0 and y>0}
            mult = set(Counter(rows).values())
            report = grid(points,a,b)
            report.update(line=line,partner=drug,coord_multiplicity=sorted(mult),origin=(0,0) in rows,
                          full_margins=points==set(product(a,b)))
            sites[site].append(report)
            assert site not in shared[line,drug]
            shared[line,drug][site]=(a,b)
    assert sorted(sites) == ['INT-NA','ITMP','KI']
    subsets = list(combinations(sorted(sites),2))+[tuple(sorted(sites))]
    return dict(sites={k:dict(**summarize(v),records=v) for k,v in sites.items()},
                common_axes={'+'.join(s):shared_coordinates(shared,s) for s in subsets},
                alternate_INT_NA={'+'.join(s):shared_coordinates(shared,s,True)
                                  for s in subsets if 'INT-NA' in s}, plate_identifier=False)


def review(root):
    inventory = Path('results/growth1108_inventory.json').read_bytes()
    assert sha256(inventory).hexdigest()==PIN
    collections = json.loads(inventory)['collections']
    def approved(name):
        for f in collections[name]['files']:
            if '4drugs' in f['name'] or 'growth calculation' in f['name']:
                continue
            p = root/name/f['name']
            assert sha256(p.read_bytes()).hexdigest()==f['local_sha256']
            yield p
    table, = approved('resistance')
    packets = list(approved('ring'))
    assert len(packets)==15
    return dict(study=1111,source=PIN,resistance=resistance(table),ring=ring(packets))


if __name__ == '__main__':
    print(json.dumps(review(Path(sys.argv[1])),indent=2))
