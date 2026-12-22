"""961. Isolate one public supplement and emit structural metadata only."""
import hashlib
import io
import json
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import zlib

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-viability-trondheim')
ARTICLE = 'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13793259/fullTextXML'
MEMBER = '41540_2026_783_MOESM2_ESM.zip'
URL = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC13793259.1/'+MEMBER
SIZE = 421070
ETAG = '"d8daf1f3321ff99a14ec72eaec55695c"'
PLAN = 'c0b14d3cfee48ea6efbef1e8f8572f192f4ef095ba513d8bfc680c057409686c'
AMENDMENT = 'ad253aa394426a5a15b47675b3024c09a982ba4fc34109fcb8fc56b45cfcc0b2'
DIRECTORY = '9bf6a92b167313afc99ee9a1fcaf341216f8a60387f666e764ceb5a4946d5646'
SPECIFIC = re.compile(r'Supplementary_Data4_[^/]+\.xlsx')
FILE = re.compile(r'(?:supp(?:lement(?:ary|al)?)?[ _.-]*)?data[ _.-]*s?0?4\.xlsx', re.I)
OUTPUT = 'supplementary_data_4.xlsx'
# Exact matches only. Known role words accompanied by text or numbers are masked.
TERMS = set("""cell|line|cell line|cell lines|cell-line|cell_line|cellline|sample|sample id|cell line id|cell_line_name|cell_line|cell line name|origin|tissue|compound|compound name|drug name|drug|drugs|monotherapy|combination|combinations|drug combination|drug combinations|drug pair|drug pairs|pair|single agent|single agents|single drug|single drugs|single|control|dmso|digitonin|reference|viability|viability (%)|cell viability|cell viability (%)|normalized viability|normalised viability|inhibition|inhibition (%)|% inhibition|% viability|response|response (%)|percent inhibition|growth|dose|dose unit|concentration|concentration unit|conc|conc.unit|unit|units|nm|µm|μm|um|plate|plate id|plate_id|plateid|plate barcode|barcode|well|well id|position|row|column|col|experiment|experiment id|batch|batch id|repeat|replicate|replicates|replicate id|biological replicate|method|assay|id|block_id|block id|condition|target|mechanism|compound id|drug id|inchi|inchikey|smiles|pubchem id|cas|cas number|synergy|synergy score|synergy scores|hsa|bliss|loewe|zip|hsa score|dss|ic50|auc|ed50|ec50|luminescence|normalized response|normalised response|raw data|drug screening|combination screen|sensitivity|plate map|drug list|compounds|concentrations|drug concentrations|screen|description|matrix|rlu|controls|combo|combinations tested""".split('|'))
for base in ('drug','drug name','drug id','drug_name','compound','compound name','concentration','dose','conc','unit'):
    TERMS.update(base+sep+tag for sep in (' ','','_','.') for tag in ('a','b','1','2','row','col'))
    TERMS.update(base+' ('+unit+')' for unit in ('nm','um','µm','μm'))


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def require(condition):
    if not condition:
        raise ValueError('unsupported archive structure')


def select(size, fetch, pinned=False):
    """Read EOCD and directory first. Reject comments, split archives and ZIP64."""
    record = fetch(size-22,22)
    sig,disk,first,n,total,length,start,comment = struct.unpack('<4s4H2LH',record)
    require(sig==b'PK\x05\x06' and disk==first==comment==0 and 0<n==total<200
            and start+length==size-22)
    # A directory-only ZIP suffices to enumerate records. Local offsets in
    # zipfile are then relative to this shortened copy, so restore the shift.
    directory = fetch(start,length)
    if pinned:
        require(start==420322 and length==726 and sha(directory)==DIRECTORY)
    with ZipFile(io.BytesIO(directory+record)) as z:
        items = z.infolist()
        require(len(items)==n and len({i.filename for i in items})==n)
        matches = [i for i in items if any(p.fullmatch(i.filename.split('/')[-1])
                                         for p in (FILE, SPECIFIC))]
        if len(matches)!=1:
            raise ValueError('ambiguous workbook identification')
        info = matches[0]
    offset = info.header_offset+start
    if pinned:
        require(offset==112253 and info.file_size==37585 and n==6)
    require(0<=offset<start and info.compress_type in (0,8) and not info.flag_bits&1)
    require(0<info.file_size<=20000000 and info.compress_size<=size)
    meta = fetch(offset,30)
    a,b = struct.unpack('<HH',meta[-4:])
    require(meta[:4]==b'PK\x03\x04' and a>0 and offset+30+a+b+info.compress_size<=start)
    filename = fetch(offset+30,a)
    require(filename.decode('utf-8' if info.flag_bits&2048 else 'cp437')==info.filename)
    body = fetch(offset+30+a+b,info.compress_size)
    if info.compress_type:
        unpacker = zlib.decompressobj(-15)
        body = unpacker.decompress(body,info.file_size+1)
        require(unpacker.eof and not unpacker.unused_data)
    require(len(body)==info.file_size and zlib.crc32(body)==info.CRC)
    return 'Supplementary Data 4.xlsx',body,n


def allowed(text):
    label = text.strip().lower()
    return label if label in TERMS else None


def columns(blob):
    """Read only worksheet prefixes. Discard values before inspecting text roles."""
    def xml(path):
        content = book.read(path)
        require(b'<!' not in content)
        return ET.fromstring(content)
    with ZipFile(io.BytesIO(blob)) as book:
        paths = set(book.namelist())
        require(len(paths)==len(book.infolist()) and sum(i.file_size for i in book.infolist())<64000000)
        links = {e.attrib['Id']:e.attrib['Target'] for e in xml('xl/_rels/workbook.xml.rels')}
        sheets = xml('xl/workbook.xml').findall('.//{*}sheet')
        require(0<len(sheets)<100)
        shared = []
        if 'xl/sharedStrings.xml' in paths:
            shared = [allowed(''.join(t.text or '' for t in s.iterfind('.//{*}t')))
                      for s in xml('xl/sharedStrings.xml').findall('{*}si')]
        table = []
        for j,sheet in enumerate(sheets,1):
            ident, = [v for k,v in sheet.attrib.items() if k.endswith('}id')]
            path = links[ident].removeprefix('/xl/')
            require(re.fullmatch(r'worksheets/sheet[0-9]+\.xml',path))
            dims = None
            headings = {}
            with book.open('xl/'+path) as stream:
                # Take the prefix through the last permitted row only. Never
                # parse a numerical cell, any formula or a text formula result.
                prefix = stream.read(1024*1024)
                require(b'<!' not in prefix)
                m = re.search(rb'<dimension\s+ref="([A-Z]+[0-9]+(?::[A-Z]+[0-9]+)?)"',prefix)
                if m:
                    dims=m[1].decode('ascii')
                i = 0
                for i,row in enumerate(re.finditer(rb'<row\b[^>]*\br="(\d+)"[^>]*?(?:/>|>.*?</row>)',prefix,re.S),1):
                    if i>12 or int(row[1])>12:
                        break
                    for c in re.finditer(rb'<c\b([^>]*)?(?<!/)>(.*?)</c>',row[0],re.S):
                        attrs,content = c.groups()
                        key = re.search(rb'\br="([A-Z]+)([0-9]+)"',attrs)
                        if not key or key[2]!=row[1] or re.search(rb'<f\b',content):
                            continue
                        label = None
                        if re.search(rb'\bt="s"',attrs):
                            v = re.fullmatch(rb'<v>([0-9]{1,8})</v>',content)
                            require(v is not None and int(v[1])<len(shared))
                            label = shared[int(v[1])]
                        if re.search(rb'\bt="inlineStr"',attrs):
                            v = re.fullmatch(rb'<is><t>([^<]{1,64})</t></is>',content)
                            if v:
                                label = allowed(v[1].decode('utf8'))
                        if label:
                            headings[(key[1]+key[2]).decode('ascii')] = label
                    if i==12:
                        break
                require(b'</sheetData>' in prefix or i==12 or i>0 and int(row[1])>12)
            table.append(dict(index=j,title=allowed(sheet.attrib['name']),dimensions=dims,headings=headings))
        return table


def partial(start,length):
    require(0<=start<start+length<=SIZE)
    limits = f'{start}-{start+length-1}'
    with urlopen(Request(URL,headers={'Range':'bytes='+limits,'If-Match':ETAG,
                                      'Accept-Encoding':'identity'}),timeout=15) as page:
        headers=page.headers
        require(page.status==206 and page.url==URL and headers['Content-Range']==f'bytes {limits}/{SIZE}'
                and headers['ETag']==ETAG and headers['Content-Length']==str(length))
        packet=page.read(length+1)
        require(len(packet)==length)
        return packet


def capture():
    require(sha(Path('docs/systems_viability_trondheim_plan.md').read_bytes())==PLAN)
    require(sha(Path('docs/systems_viability_trondheim_filename.md').read_bytes())==AMENDMENT)
    receipt = {'study':961,'filename_plan':AMENDMENT,'plan':PLAN,'script':sha(Path(__file__).read_bytes()),'source':ARTICLE,
               'url':URL,'size':SIZE,'etag':ETAG,'modified':'Wed, 25 Nov 2026 05:23:01 GMT','ranges':[]}

    def fetch(start,length):
        block=partial(start,length)
        receipt['ranges'].append(dict(start=start,length=length,sha256=sha(block)))
        return block

    name,blob,count = select(SIZE,fetch,pinned=True)
    destination = OUT/'sealed'/OUTPUT
    with destination.open('xb') as f:
        f.write(blob)
    destination.chmod(0o400)
    receipt.update(name=name,entries=count,workbook_sha256=sha(blob),bytes=len(blob))
    with (OUT/'metadata/acquisition.json').open('x') as out:
        json.dump(receipt,out,indent=2)
        out.write('\n')


def issue():
    path=OUT/'metadata/acquisition.json'
    receipt=json.loads(path.read_bytes())
    blob=(OUT/'sealed'/OUTPUT).read_bytes()
    require(receipt['plan']==PLAN and receipt['script']==sha(Path(__file__).read_bytes())
            and sha(blob)==receipt['workbook_sha256'] and receipt['url']==URL)
    with (OUT/'design.json').open('x') as out:
        json.dump(dict(study=961,acquisition_sha256=sha(path.read_bytes()),
                       receipt=receipt,worksheets=columns(blob)),out,indent=2)
        out.write('\n')


if __name__=='__main__':
    import sys
    import signal
    signal.alarm(90)
    try:
        {'capture':capture,'issue':issue}[sys.argv[1]]()
    except Exception as failure:
        # Never serialize input, exception details, XML or unexpected labels.
        print('projection stopped',type(failure).__name__,getattr(failure,'code',None))
        sys.exit(1)
