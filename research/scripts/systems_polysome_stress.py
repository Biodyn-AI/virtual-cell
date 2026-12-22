"""Study 833. Metadata and one bounded first line only. Never read a gene row."""
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlencode
from urllib.request import build_opener, Request
import zlib

from scripts.systems_redistribution_design import REPO, NoRedirect, checked, manifest, match_runs, require


ROOT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-polysome-stress')
PLAN = '8e77d406f47b6462a789ecc47897873aa43bd8b2e56720e4292db66fba0aef65'
REVISION = '1b4e3d2d1939460c207206b3411fc63ae1737038'
SITES = {'NCI':('GSE94693','PRJNA371832','NCI','GPL16791',6),
         'Indiana':('GSE99745','PRJNA389466','Indiana University School of Medicine','GPL18573',3),
         'Curie':('GSE274146','PRJNA1145281','Institut Curie','GPL24676',3)}
PREFIX = 'https://ftp.ncbi.nlm.nih.gov/geo/'
LIMITS = (256,512,1024,2048)
CLIENT = build_opener(NoRedirect())


def source(site):
    series = SITES[site][0]
    group = series[:-3]+'nnn/'
    if site=='Curie':
        return PREFIX+'series/'+group+series+'/suppl/'+series+'_tablecounts_raw.csv.gz'
    return PREFIX+'rnaseq_counts/'+group+series+'_raw_counts_GRCh38.p13_NCBI.tsv.gz'


def design(site):
    """Match both accession and full sample title. No header order assumptions."""
    slots = {}
    def add(start,arm,fraction,title,attrs):
        for j in range(SITES[site][-1]):
            group = (arm,fraction,j+1) if fraction else None
            slots['GSM'+str(start+j)] = group,title+str(j+1),set(attrs)
    for i,arm in enumerate(('control','treated')):
        if site=='NCI':
            exposure = ('mock irradiated','treated with 2Gy')[i]
            name = 'NSC11 cells '+exposure+', collected at 1h, '
            for f,kind in enumerate(('Total RNA','Polysome-bound RNA'+(' RNA' if i else ''))):
                add(2480997+12*f+6*i,arm,('input','poly')[f],name+kind+', biological replicate ',
                    ['strain: NSC11','tissue: Glioblastoma stem-like cells'])
        elif site=='Indiana':
            for j,(kind,frac) in enumerate(zip(('total','mono','poly'),('Whole Cell Lysate','Monosome','Polysome'))):
                add(2651136+9*i+3*j,arm,('input',None,'poly')[j],('No Treatment ','UVB ')[i]+kind+', rep',
                    ['cell line: N-TERT','cell type: keratinocytes','fraction: '+frac,
                     'treatment: '+('0','100')[i]+' J/m2 UVB + 8hr incubation'])
        else:
            for j,label in enumerate(('GLU_CTRL','GLU_HK2','GLU_PKM2','GLU_GAPDH') if not i else ('GAL_CTRL',)):
                for f,kind in enumerate(('total','polysomal')):
                    add(8444257+24*i+6*j+3*f,arm,None if j else ('input','poly')[f],
                        kind+'RNA_'+label+'_REP',['cell line: A375','cell type: melanoma','fraction: '+kind+' RNA'])
    return slots


def identities(rows,runs,project):
    """Use SRX as the join key, then independently compare GSM sample titles and BioSamples."""
    names = {re.findall(r'SRX[0-9]+',' '.join(r['Sample_relation']))[0]:r['id'] for r in rows}
    require(len(names)==len(rows) and all(r['experiment_accession'] in names
            and r['library_strategy']=='RNA-Seq' and r['library_source']=='TRANSCRIPTOMIC' for r in runs),
            'Incomplete RNA-seq identities')
    return match_runs([dict(r,library_name=names[r['experiment_accession']]) for r in runs],rows,project)


def write(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as out:
        print(json.dumps(record,sort_keys=True,indent=2,ensure_ascii=False),file=out)
    return sha256(path.read_bytes()).hexdigest()


def metadata(url):
    time.sleep(.5)
    with CLIENT.open(url,timeout=45) as response:
        require(response.status==200 and response.url==url,'Metadata unavailable')
        body = response.read(2_000_000)
        require(len(body)<2_000_000,'Oversized metadata')
    return dict(url=url,sha256=sha256(body).hexdigest()),body.decode()


def geo(series,form):
    url = f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={series}&targ={form}&form=text&view=brief'
    note,body = metadata(url)
    rows = []
    for line in body.splitlines():
        key,_,value = line.partition(' = ')
        if key in ('^SERIES','^SAMPLE'):
            rows.append(dict(id=value))
        if key in ('!Series_contact_institute','!Series_contributor','!Series_relation','!Series_platform_id',
                   '!Series_pubmed_id','!Series_supplementary_file','!Series_overall_design','!Sample_relation',
                   '!Sample_organism_ch1','!Sample_title','!Sample_platform_id','!Sample_characteristics_ch1'):
            rows[-1].setdefault(key[1:],[]).append(value)
    return dict(note,records=rows)


def collect():
    """Fetch only brief GEO metadata, ENA run records and HTTP HEAD."""
    for site,(series,project,*_) in SITES.items():
        path = ROOT/'metadata'/(site+'.json')
        if path.exists():
            continue
        fields = 'run_accession,study_accession,sample_accession,experiment_accession,sample_title,' \
                 'library_strategy,library_source,library_selection,scientific_name,tax_id'
        url = 'https://www.ebi.ac.uk/ena/portal/api/filereport?'+urlencode(
            dict(accession=project,result='read_run',fields=fields,format='tsv'))
        ena,body = metadata(url)
        ena['records'] = list(csv.DictReader(body.splitlines(),delimiter='\t'))
        with CLIENT.open(Request(source(site),method='HEAD'),timeout=30) as reply:
            require(reply.status==200 and reply.url==source(site),'Unrecognized count source')
            head = dict(url=reply.url,size=int(reply.headers['Content-Length']),modified=reply.headers['Last-Modified'])
            require(head['size']>max(LIMITS) and head['modified'],'Missing source dimensions')
        print(site,write(path,dict(series=geo(series,'self'),samples=geo(series,'gsm'),ena=ena,source=head)),flush=True)


def provenance():
    labs,authors,seen,files = set(),set(),set(),{}
    for site,(series,project,lab,platform,n) in SITES.items():
        note = json.loads((ROOT/'metadata'/(site+'.json')).read_bytes())
        [study] = note['series']['records']
        rows = note['samples']['records']
        staff = set(study['Series_contributor'])
        require(study['id']==series and study['Series_contact_institute']==[lab] and lab not in labs
                and staff and authors.isdisjoint(staff) and study['Series_platform_id']==[platform]
                and any(k.endswith('/'+project) for k in study['Series_relation'])
                and note['source']['url']==source(site),'Unexpected source or overlapping project')
        if site=='Curie':
            require(source(site).replace('https:','ftp:') in study['Series_supplementary_file'],'Table changed')
        labs.add(lab)
        authors.update(staff)
        seen.update((series,project))
        runs = identities(rows,note['ena']['records'],project)
        expected = design(site)
        require(set(runs)==set(expected),'Incomplete study')
        samples = {}
        for row in rows:
            key = row['id']
            run = runs[key]
            group,title,attrs = expected[key]
            require(row['Sample_platform_id']==[platform] and row['Sample_title']==[title]
                    and set(row['Sample_characteristics_ch1'])==attrs,'Sample design conflict')
            sample = dict(title=title,group=group,biosample=run['sample_accession'],
                          experiment=run['experiment_accession'],run=run['run_accession'])
            ids = {key,sample['biosample'],sample['experiment'],sample['run']}
            require(len(ids)==4 and seen.isdisjoint(ids),'Repeated identifier')
            seen.update(ids)
            samples[key] = sample
        groups = [v['group'] for v in samples.values() if v['group']]
        require(len(groups)==4*n and set(groups)==set(product(('control','treated'),('input','poly'),range(1,n+1))),
                'Incomplete sample grid')
        files[site] = dict(note['source'],series=series,project=project,lab=lab,platform=platform,
                           replicates=n,samples=samples)
    return files,seen


def prior():
    _,ids = provenance()
    cmd = ['git','grep','--threads=1','-l','-I','-w','-F','-f','-',REVISION,'--']
    found = subprocess.run(cmd,cwd=REPO,input='\n'.join(sorted(ids))+'\n',text=True,capture_output=True)
    require(found.returncode==1 and not found.stdout and not found.stderr,'Inspect prior identifier overlap')
    print(write(ROOT/'metadata'/'prior.json',dict(revision=REVISION,identifiers=sorted(ids),hits=[])))


def first_line(block):
    """Stop decompression on the first LF. Never flush the decoder or request a second line."""
    require(block.startswith(b'\x1f\x8b'),'Not gzip')
    stream = zlib.decompressobj(31)
    line = bytearray()
    for _ in range(8192):
        try:
            byte = stream.decompress(block,1)
        except zlib.error:
            raise ValueError('Malformed gzip header') from None
        if not byte:
            require(not stream.eof,'Missing newline')
            return None
        require(byte!=b'\0','Binary header')
        line.extend(byte)
        if byte==b'\n':
            return bytes(line)
        block = stream.unconsumed_tail
    raise ValueError('Oversized header')


def prefix(response,entry,size):
    h = response.headers
    extent = f"bytes 0-{size-1}/{entry['size']}"
    require(size in LIMITS and entry['size']>max(LIMITS) and response.status==206
            and response.url==entry['url'] and h.get_all('Content-Range')==[extent]
            and h.get_all('Content-Length')==[str(size)] and h.get_all('Last-Modified')==[entry['modified']]
            and h.get_all('Content-Encoding',['identity'])==['identity']
            and not {'location','transfer-encoding'}.intersection(k.lower() for k in h),'Range mismatch')
    block = response.read(size)
    require(len(block)==size,'Truncated range')
    return first_line(block),dict(content_range=extent,sha256=sha256(block).hexdigest(),
                                  etag=h.get('ETag'),status=206)


def columns(site,labels,samples):
    def canonical(text):
        return re.sub('[^a-z0-9]','',text.lower())
    split = len(labels)-len(samples)
    annotations = [canonical(k) for k in labels[:split]]
    if site=='Curie':
        known = {'','gene','geneid','genename','genesymbol','ensembl','ensemblid','ensemblgeneid',
                 'chr','chromosome','start','end','strand','length','genelength','genebiotype','genetype'}
        require(1<=split<=8 and len(set(annotations))==split and set(annotations)<=known,'Unknown annotation')
    else:
        require(split==1 and annotations==['geneid'],'Unexpected NCBI header')
    index = {canonical(label):j for j,label in enumerate(labels) if j>=split}
    require(len(index)==len(samples) and '' not in index,'Invalid sample labels')
    matched = []
    for field in ('id','title','experiment','biosample','run'):
        aliases = {key:canonical(key if field=='id' else row[field]) for key,row in samples.items()}
        if set(aliases.values())==set(index):
            matched.append({key:index[alias] for key,alias in aliases.items()})
    require(len(matched)==1,'Incomplete or ambiguous column identities')
    return matched[0]


def verify(lock):
    pins = manifest(ROOT/'frozen.sha256',lock)
    require(pins['plan.md']==PLAN and set(pins)=={'plan.md','program.json','metadata/prior.json',
            *('metadata/'+site+'.json' for site in SITES)},'Incomplete source freeze')
    for name,pin in pins.items():
        checked(ROOT/name,pin)
    registry = json.loads((ROOT/'program.json').read_text())
    require(set(registry)=={'docs/repeat_systems_polysome_stress_plan.md','scripts/systems_polysome_stress.py',
            'scripts/systems_redistribution_design.py','tests/test_systems_polysome_stress.py'},'Incomplete program')
    for name,pin in registry.items():
        checked(REPO/name,pin)
    checked(REPO/'docs/repeat_systems_polysome_stress_plan.md',PLAN)
    files,ids = provenance()
    require(json.loads((ROOT/'metadata/prior.json').read_text())==
            dict(revision=REVISION,identifiers=sorted(ids),hits=[]),'Prior check changed')
    return files


def capture(lock):
    for site,entry in verify(lock).items():
        path = ROOT/'headers'/(site+'.json')
        if path.exists():
            continue
        ranges = []
        for size in LIMITS:
            request = Request(entry['url'],headers={'Range':f'bytes=0-{size-1}','Accept-Encoding':'identity'})
            with CLIENT.open(request,timeout=45) as response:
                line,info = prefix(response,entry,size)
            ranges.append(info)
            if line is not None:
                break
        require(line is not None,'No complete header in allowed ranges')
        note = dict(lock=lock,site=site,url=entry['url'],ranges=ranges,line=line.decode('utf-8'),
                    header_sha256=sha256(line).hexdigest())
        print(site,write(path,note),flush=True)


def issue(lock):
    files = verify(lock)
    for site,entry in files.items():
        path = ROOT/'headers'/(site+'.json')
        note = json.loads(path.read_bytes())
        line = note['line']
        require(note['site']==site and note['url']==entry['url'] and note['lock']==lock
                and note['header_sha256']==sha256(line.encode()).hexdigest()
                and line.count('\n')==1 and line.endswith('\n') and 1<=len(note['ranges'])<=len(LIMITS),
                'Unexpected header record')
        for size,info in zip(LIMITS,note['ranges']):
            require(info['status']==206 and info['content_range']==f"bytes 0-{size-1}/{entry['size']}"
                    and re.fullmatch('[a-f0-9]{64}',info['sha256']),'Invalid range record')
        delimiter = ';' if site=='Curie' else '\t'
        labels = next(csv.reader([line.removeprefix('\ufeff')],delimiter=delimiter,strict=True))
        entry.update(delimiter=delimiter,header=labels,header_sha256=note['header_sha256'],ranges=note['ranges'],
                     record_sha256=sha256(path.read_bytes()).hexdigest())
        try:
            entry['columns'] = columns(site,labels,entry['samples'])
            entry['excluded'] = sorted(j for k,j in entry['columns'].items() if not entry['samples'][k]['group'])
            entry['annotation'] = list(range(len(labels)-len(entry['samples'])))
            entry['eligible'] = True
        except ValueError as exc:
            entry.update(eligible=False,reason=str(exc))
    return dict(study=833,lock=lock,plan=PLAN,files=files,
                primary_pair=all(files[k]['eligible'] for k in ('NCI','Indiana')))


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='metadata':
        collect()
        prior()
    elif mode=='headers':
        capture(sys.argv[2])
    elif mode=='issue':
        print(write(ROOT/'issued/issued.json',issue(sys.argv[2])))
    elif mode=='replay':
        require(issue(sys.argv[2])==json.loads(checked(ROOT/'issued/issued.json',sys.argv[3])),'Replay mismatch')
    else:
        raise ValueError('Unknown mode')
