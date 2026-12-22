"""Study 781. Authenticate HaCaT GEO metadata and individual first lines only."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen
import zlib

REPO = Path(__file__).resolve().parents[1]
PLAN = 'ea662ce8f0ef5c3d7162f212709cdbaa73259c563572c4536bb6676a64077f0d'
LIST = 'a93ad8fe877b08e8322c3e2e53b0abc432ace6231d2d7669564fb5fefd924de7'
MANIFEST = 'e6e247ccf7fb2cfc50cb049f711c6f22dc27bbf162e72fb60fdaeb8223404c50'
LEDGER = '7d4f086d6bc371df80926e2dbe82ba4ee7006ebd713b46b4e39caedbd029f402'
HEADERS = 'ebb738af771b67fb0a11c9e17480b60e936774c84be90ce9dfdc3ff2dd282d23'
CODE = ('scripts/systems_hacat_design.py','tests/test_systems_hacat_design.py')
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/'
LIST_URL = BASE+'series/GSE202nnn/GSE202512/suppl/filelist.txt'
COUNTS = 'GSE279122_raw_counts.txt.gz'
LIMIT = 16384


def header(prefix):
    """Request one byte of output at a time. Never flush to the following row."""
    if not prefix.startswith(b'\x1f\x8b'):
        raise ValueError('Expected gzip')
    inflater = zlib.decompressobj(31)
    line = bytearray()
    for _ in range(4096):
        byte = inflater.decompress(prefix,1)
        if not byte or byte in (b'\x00',b'\xd0') or (line==b'P' and byte==b'K'):
            raise ValueError('Unexpected binary or incomplete first line')
        line.extend(byte)
        if byte==b'\n':
            break
        prefix = inflater.unconsumed_tail
    else:
        raise ValueError('First line exceeds permitted length')
    labels = line.rstrip(b'\r\n').split(b'\t')
    tokens = [re.sub(b'[^a-z]',b'',label.lower()) for label in labels]
    technical = {b'geneid',b'gene',b'genename',b'genesymbol',b'ensemblid',b'ensembl',
                 b'ensemblgeneid',b'entrezid',b'entrez',b'symbol',b'id',b'fpkm'}
    if len(labels)<2 or (tokens[0] not in technical and len(technical.intersection(tokens))<2):
        raise ValueError('Unrecognized first line')
    return [label.decode('utf-8-sig') for label in labels],sha256(line).hexdigest()


def inspect_prefix(response):
    """Reject servers ignoring or changing the requested single range before read."""
    fields = response.headers
    match = re.fullmatch(r'bytes 0-(\d+)/(\d+)',fields.get('Content-Range',''))
    if (response.status!=206 or not match or
            fields.get('Content-Encoding','identity').lower()!='identity'):
        raise ValueError('Missing identity byte range')
    end,size = map(int,match.groups())
    if end+1!=min(size,LIMIT) or int(fields.get('Content-Length',end+1))!=end+1:
        raise ValueError('Unexpected range length')
    labels,pin = header(response.read(end+1))
    return dict(header=labels,header_sha256=pin,size=size,modified=fields.get('Last-Modified'),
                content_range=match.group(),etag=fields.get('ETag'))


def pinned(path,pin):
    blob = path.read_bytes()
    if sha256(blob).hexdigest()!=pin:
        raise ValueError(f'Changed metadata {path.name}')
    return blob


def sources(root):
    pinned(REPO/'docs/repeat_systems_hacat_design_plan.md',PLAN)
    pinned(root/'plan.md',PLAN)
    listing = pinned(root/'metadata/GSE202512.filelist.txt',LIST).decode().splitlines()
    inventory = {name:int(size) for _,name,_,size,_ in (row.split('\t') for row in listing[2:])}
    files = {COUNTS:(BASE+'series/GSE279nnn/GSE279122/suppl/'+COUNTS,None)}
    for i in range(6):
        gsm = 'GSM'+str(6123353+i)
        tag = 'Blank' if i<3 else 'EGF'
        name = f'{gsm}_{tag}-{i%3+1}.gene.fpkm.xls.gz'
        url = BASE+f'samples/GSM6123nnn/{gsm}/suppl/'+name
        files[name] = url,inventory[name]
    return files


def collect(root):
    for name,(url,size) in sources(root).items():
        path = root/'metadata'/(name+'.header.json')
        if path.exists():
            continue
        time.sleep(.65)
        request = Request(url,headers={'Range':f'bytes=0-{LIMIT-1}','Accept-Encoding':'identity'})
        with urlopen(request,timeout=25) as response:
            if response.geturl()!=url:
                raise ValueError('Changed source URL')
            entry = inspect_prefix(response)
        if size is not None and size!=entry['size']:
            raise ValueError('Inventory size mismatch')
        with path.open('x') as out:
            json.dump(dict(url=url,**entry),out,indent=2)
            out.write('\n')
        print('Verified first line',name,flush=True)


def column(site,labels,titles,title):
    """Cross-check even excluded arms to catch shifts and repeated labels."""
    if site=='Nanyang':
        if labels!=['gene_id','transcript_id(s)','length','expected_count','FPKM','SymbolID',
                    'Cellular Component','Molecular Function','Biological Process',
                    'Kegg Orthology','Nr Description']:
            raise ValueError('Nanyang first line changed')
        return labels.index('FPKM')
    if (site!='Emory' or labels[:3]!=['ensgene','ENTREZ','SYMBOL']
            or len(set(titles))!=len(titles) or sorted(labels[3:])!=sorted(titles)):
        raise ValueError('Emory first line does not match all sample titles')
    return labels.index(title)


def verify_file(entry,url,size):
    raw = ('\t'.join(entry['header'])+'\n').encode()
    if (entry['url']!=url or (size is not None and size!=entry['size'])
            or entry['size']<=LIMIT or entry['content_range']!=f"bytes 0-{LIMIT-1}/{entry['size']}"
            or sha256(raw).hexdigest()!=entry['header_sha256']):
        raise ValueError('Header provenance mismatch')


def check_sample(site,item,record):
    group,rep = item['arm'],item['rep']
    if group not in ('EGF','control') or rep not in (1,2,3):
        raise ValueError('Unexpected group')
    treated = group=='EGF'
    if site=='Nanyang':
        gsm = 6123353+rep-1+3*treated
        prefix = 'EGF, 10 nM, 24 h' if treated else 'control'
        title = f'HaCaT cells, {prefix} {rep}'
        treatment = ('epidermal growth factor (EGF) (10 nM) in serum free media'
                     if treated else 'Serum free media')
        details = '24 h  post confluent cells'
        units = 'FPKM'
    else:
        index = 1+4*(rep-1)+treated
        gsm = 8561791+index
        title = f"{index}_{'EGF_treated' if treated else 'untreated'}_cells_R{rep}"
        treatment = 'EGF' if treated else 'Control'
        details = 'EGF (1000 ng/ml)'
        units = 'raw counts'
    protocol = ' '.join(record['Sample_treatment_protocol_ch1'])
    links = ' '.join(record['Sample_relation'])
    if (item['gsm']!=f'GSM{gsm}' or record['id']!=item['gsm'] or record['Sample_title']!=[title]
            or item['title']!=title or record['Sample_organism_ch1']!=['Homo sapiens']
            or not {'cell line: HaCaT','treatment: '+treatment}.issubset(record['Sample_characteristics_ch1'])
            or details not in protocol or '24 h' not in protocol
            or units not in ' '.join(record['Sample_data_processing'])
            or re.findall(r'SAMN[0-9]+',links)!=[item['biosample']]
            or re.findall(r'SRX[0-9]+',links)!=[item['sra']]):
        raise ValueError('Sample metadata contradict design')


def manifest(path,pin):
    return {name:checksum for checksum,name in (
        row.split('  ',1) for row in pinned(path,pin).decode().splitlines())}


def receipt(root):
    """Offline assembly from study 780 and seven authenticated header records."""
    meta = root/'metadata'
    prior = meta/'prior'
    original = manifest(prior/'SHA256SUMS',MANIFEST)
    if original['validation.json']!=LEDGER:
        raise ValueError('Unrecognized roster')
    roster = json.loads(pinned(prior/'validation.json',LEDGER))['provisional_roster']
    pins = manifest(meta/'headers.sha256',HEADERS)
    entries = {}
    for name,(url,size) in sources(root).items():
        file = name+'.header.json'
        entries[name] = json.loads(pinned(meta/file,pins[file]))
        verify_file(entries[name],url,size)
    sites,ids,authors = {},set(),set()
    for site,code,units in [('Nanyang','GSE202512','FPKM'),('Emory','GSE279122','counts')]:
        record = roster[code]
        metadata = {}
        for kind in ('self','gsm'):
            file = f'{code}.{kind}.json'
            metadata[kind] = json.loads(pinned(prior/file,original[file]))['metadata']
        series, = metadata['self']
        rows = {r['id']:r for r in metadata['gsm']}
        titles = [r['Sample_title'][0] for r in rows.values()]
        if (series['id']!=code or series['Series_contact_institute']!=[record['lab']]
                or series['Series_platform_id']!=[record['assay']]
                or authors.intersection(series['Series_contributor'])
                or len(rows)!=(9 if site=='Nanyang' else 12)
                or len(record['selected'])!=6 or len({r['arm'] for r in record['selected']})!=2
                or not any(link.endswith('/'+record['declared']) for link in series['Series_supplementary_file'])):
            raise ValueError('Series conflict')
        authors.update(series['Series_contributor'])
        files,samples = {},[]
        for item in record['selected']:
            gsm = item['gsm']
            row = rows[gsm]
            check_sample(site,item,row)
            keys = {gsm,item['biosample'],item['sra']}
            if ids.intersection(keys) or row['Sample_platform_id']!=[record['assay']]:
                raise ValueError('Duplicate sample or different platform')
            ids.update(keys)
            name = COUNTS
            if site=='Nanyang':
                name, = (key for key in entries if key.startswith(gsm+'_'))
            files[name] = entries[name]
            j = column(site,entries[name]['header'],titles,item['title'])
            samples.append(dict(item,file=name,column=j))
        sites[site] = dict(status='ready',series=code,units=units,lab=record['lab'],
                           platform=record['assay'],files=files,samples=samples)
    if len({s['lab'] for s in sites.values()})!=2:
        raise ValueError('Common laboratory')
    return dict(study=781,plan=PLAN,prior=MANIFEST,roster=LEDGER,headers=HEADERS,
                inventory=dict(url=LIST_URL,sha256=LIST),column_base=0,
                code={key:sha256((REPO/key).read_bytes()).hexdigest() for key in CODE},sites=sites)


if __name__=='__main__':
    mode,folder = sys.argv[1:]
    root = Path(folder).resolve()
    if mode=='collect':
        collect(root)
    elif mode=='verify':
        print(json.dumps(receipt(root),indent=2))
    else:
        raise ValueError('Expected collect or verify')
