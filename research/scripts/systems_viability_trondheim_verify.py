"""961. Independent schema check and audit of the frozen, design-only rosters."""
from collections import Counter, defaultdict
from decimal import Decimal
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from xml.dom import minidom
from zipfile import ZipFile

# Import only the closed vocabulary, so the reviewer cannot expand permissions.
from scripts.systems_viability_trondheim import TERMS

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-viability-trondheim')
PIN = '89a73f2e9f5137fa8b4259e4ed2ab2a795ffe11f4eafadbd03895d783365bdb3'
ROSTER = 'd3ec21e52f64f6029910ddbbac2f4fbc0ab2a7aadc39a76e80d132521fb60852'
ARTICLE = 'ac86a89045717d3111f3444e4a3f3e3ada88e998c1491601f5a428e9dff81f41'


def ensure(condition):
    if not condition:
        raise ValueError('incompatible design')


def checked(path,pin):
    content=Path(path).read_bytes()
    ensure(hashlib.sha256(content).hexdigest()==pin)
    return content


def dimensions(payload):
    """Use a separate DOM for package metadata and read only allowed heading references."""
    with ZipFile(io.BytesIO(payload)) as z:
        def elements(path,tag):
            body=z.read('xl/'+path)
            ensure(b'<!' not in body)
            return minidom.parseString(body).getElementsByTagName(tag)

        def lookup(value):
            word=value.strip().lower()
            return word if word in TERMS else None

        paths={rel.getAttribute('Id'):rel.getAttribute('Target').removeprefix('/xl/')
               for rel in elements('_rels/workbook.xml.rels','Relationship')}
        glossary={i:lookup(''.join(n.firstChild.data for n in entry.getElementsByTagName('t') if n.firstChild))
                  for i,entry in enumerate(elements('sharedStrings.xml','si'))}
        entries=[]
        capacity=0
        for index,sheet in enumerate(elements('workbook.xml','sheet'),1):
            member=paths[sheet.getAttribute('r:id')]
            ensure(re.fullmatch('worksheets/sheet[0-9]+[.]xml',member))
            with z.open('xl/'+member) as stream:
                prefix=stream.read(2**20)
            dims=re.search(b'<dimension ref="(A1:([A-Z]+)([1-9][0-9]*))"',prefix)
            ensure(dims is not None)
            width=sum((v-64)*26**i for i,v in enumerate(dims[2][::-1]))
            capacity+=width*int(dims[3])
            # Isolate allowed text cells by attributes before looking for an
            # index. No numerical field or formula is interpreted as text.
            headings={}
            for part in prefix.split(b'<row ',13)[1:13]:
                num=re.match(rb'[^>]*?\br="([0-9]+)"',part)
                ensure(num is not None)
                if int(num[1])>12:
                    break
                for cell in part.partition(b'</row>')[0].split(b'<c ')[1:]:
                    header,sep,rest=cell.partition(b'>')
                    ref=re.search(rb'\br="([A-Z]+)([0-9]+)"',header)
                    if header.endswith(b'/') or not ref or ref[2]!=num[1]:
                        continue
                    body=rest.partition(b'</c>')[0]
                    if b'<f' in body:
                        continue
                    role=None
                    if b't="s"' in header:
                        key=re.fullmatch(rb'<v>([0-9]{1,8})</v>',body)
                        ensure(key is not None)
                        role=glossary[int(key[1])]
                    elif b't="inlineStr"' in header:
                        direct=re.fullmatch(rb'<is><t>([^<]{1,64})</t></is>',body)
                        if direct:
                            role=lookup(direct[1].decode())
                    if role:
                        headings[(ref[1]+ref[2]).decode()] = role
            entries.append(dict(index=index,title=lookup(sheet.getAttribute('name')),
                                dimensions=dims[1].decode(),headings=headings))
        ensure(len(entries)==len([p for p in z.namelist() if re.fullmatch('xl/worksheets/sheet[0-9]+[.]xml',p)]))
        return entries,capacity


def panel(site,matrices,singles,targets):
    """Rebuild all target and margin references without any measured value."""
    oslo=site=='Oslo'
    def rows(records):
        for row in records:
            if row['site']==site and row['arm']=='primary':
                yield row

    occupied=set()
    def physical(row):
        key=(row['plate'],row['well']) if oslo else (row['sheet'],row['worksheet_row'])
        ensure(all(key) and key not in occupied)
        occupied.add(key)
        return key[0]

    single_plates,grid_plates=set(),set()
    arms=defaultdict(set)
    uses=defaultdict(set)
    assignments={}
    for s in rows(singles):
        single_plates.add(physical(s))
        key=s['series_id'],s['rank']
        ensure(key[1] in ('1','2','3') and s['replicate'] not in arms[key])
        arms[key].add(s['replicate'])
        dose=Decimal(s['dose'])
        ensure(dose.is_finite() and dose>0 and assignments.setdefault(key,dose)==dose)
        uses[key].add(s['plate'] if oslo else s['sheet'])
    for labels in arms.values():
        ensure(labels in ([{'1','2'},{'1','2','3'}] if oslo else [{'1'}]))

    pairs,lines,seen_series={}, {},{}
    pair_origins=defaultdict(set)
    expected=defaultdict(set)
    repeat_groups=defaultdict(set)
    touched=defaultdict(set)
    table={}
    for m in rows(matrices):
        key=m['matrix_id']
        pair=m['pair_id']
        label=m['sample']
        origin=m['origin_group']
        ensure(key not in table and lines.setdefault(label,origin)==origin)
        table[key]=origin
        drug_pair=frozenset((m['drug_a'],m['drug_b']))
        ensure(len(drug_pair)==2 and pairs.setdefault(pair,drug_pair)==drug_pair)
        pair_origins[pair].add(origin)
        ensure(m['repeat'] not in repeat_groups[pair,label])
        repeat_groups[pair,label].add(m['repeat'])
        for axis in 'ab':
            series=m['series_'+axis]
            ident=(label,m['drug_'+axis])
            ensure(seen_series.setdefault(series,ident)==ident)
            previous=Decimal('0')
            for rank in '123':
                value=Decimal(m[axis+rank])
                ensure(value>previous and assignments[series,rank]==value)
                previous=value
                for plate in uses[series,rank]:
                    touched[plate].add(key)
        expected[key]={(i,j) for i in '123' for j in '123'}
    ensure(len(set(pairs.values()))==len(pairs) and len(arms)==len(seen_series)*3)
    ensure(all(r==({''} if oslo else {'1','2','3'}) for r in repeat_groups.values()))
    total=0
    for t in rows(targets):
        key=t['matrix_id']
        pos=t['i'],t['j']
        ensure(pos in expected[key])
        expected[key].remove(pos)
        plate=physical(t)
        grid_plates.add(plate)
        touched[plate].add(key)
        total+=1
    ensure(total==9*len(table)>0 and not any(expected.values()))
    ensure(total+sum(map(len,arms.values()))==len(occupied))
    if oslo:
        ensure(all(len({table[k] for k in keys})==1 for keys in touched.values()))
    frequencies=list(map(len,touched.values()))
    return dict(pairs=len(pairs),matrices=len(table),origins=len(set(lines.values())),lines=len(lines),
                drugs=len(set().union(*pairs.values())),minimum_origins_per_pair=min(map(len,pair_origins.values())),
                targets=total,singles=len(occupied)-total,series=len(seen_series),
                single_replicates=dict(sorted(Counter(map(len,arms.values())).items())),
                known_plates=len(touched) if oslo else None,
                shared_plates=len(grid_plates&single_plates) if oslo else None,
                plate_deletion_range=[min(frequencies),max(frequencies)] if oslo else None)


def persist(destination,output,recheck):
    generated=(json.dumps(output,indent=2)+'\n').encode()
    if recheck:
        ensure(destination.read_bytes()==generated)
    else:
        with destination.open('xb') as out:
            out.write(generated)


def run(recheck=False):
    report=json.loads(checked(OUT/'design.json',PIN))
    receipt=report['receipt']
    ensure(json.loads(checked(OUT/'metadata/acquisition.json',report['acquisition_sha256']))==receipt)
    checked('scripts/systems_viability_trondheim.py',receipt['script'])
    checked('docs/systems_viability_trondheim_plan.md',receipt['plan'])
    checked('docs/systems_viability_trondheim_filename.md',receipt['filename_plan'])
    meta=json.loads(checked(OUT/'metadata/article.json',ARTICLE))
    ensure(meta['ids']['doi']=='10.1038/s41540-026-00783-3'
           and receipt['url'].endswith('/'+meta['ids']['pmcid-ver']+'/'+meta['media'][1]))
    book=checked(OUT/'sealed/supplementary_data_4.xlsx',receipt['workbook_sha256'])
    sheets,slots=dimensions(book)
    ensure(sheets==report['worksheets'] and len(book)==receipt['bytes'])
    minimum=16*44*9
    ensure(slots<minimum)
    pins=json.loads(checked('results/repeat_viability_rosters_recovery.json',ROSTER))['outputs_sha256']
    def source(name):
        key='results/repeat_viability_rosters_'+name
        return checked(key,pins[key])
    def records(kind):
        with gzip.open(io.BytesIO(source(kind+'.csv.gz')),'rt') as f:
            yield from csv.DictReader(f)

    summary=json.loads(source('summary.json'))
    counts={}
    for site in ('Oslo','RECOVER'):
        rec=panel(site,records('matrices'),records('singles'),records('targets'))
        counts[site]=rec
        ensure(rec['matrices']==summary['matrices'][site+' primary'])
    for k,j in [('series','series'),('origins','origin_groups'),('targets','targets'),('singles','single_wells'),
                ('drugs','drug_names'),('shared_plates','common_plates')]:
        ensure(counts['Oslo'][k]==summary['oslo_'+j])
    ensure(counts['RECOVER']['pairs']==summary['recover_pairs']['primary'])
    output=dict(study=961,design=PIN,roster_receipt=ROSTER,article_projection=ARTICLE,
                sheets=len(sheets),available_slots=slots,required_target_slots=minimum,
                maximum_nonoverlapping_grids_if_one_scalar_per_cell=slots//9,
                primary_designs=counts,full_pair_eligible=False,release_allowed=False)
    persist(OUT/'review.json',output,recheck)


if __name__=='__main__':
    try:
        import sys
        ensure(sys.argv[1:] in ([],['--recheck']))
        if sys.argv[1:]:
            OUT=Path.cwd()
            from scripts.systems_viability_trondheim import columns
            report=json.loads(checked(OUT/'design.json',PIN))
            payload=checked(OUT/'sealed/supplementary_data_4.xlsx',report['receipt']['workbook_sha256'])
            ensure(columns(payload)==report['worksheets'])
        run(recheck=bool(sys.argv[1:]))
        print('Study 961 design verification passed')
    except Exception as failure:
        import traceback
        print('review stopped',type(failure).__name__,[f.lineno for f in traceback.extract_tb(failure.__traceback__)])
        raise SystemExit(1) from None
