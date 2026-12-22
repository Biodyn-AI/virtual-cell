"""Separately gated Ram ZIP metadata, opaque acquisition and metadata-only XML.

No stage is authorized by importing this file or preparing a DRAFT. Response
characters may pass through the XML parser, but only header/metadata characters
are buffered, resolved or interpreted. No numerical response API exists here.
"""
from datetime import datetime, timezone
from contextlib import closing, nullcontext
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import resource
import shutil
import stat
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import xml.sax
from xml.sax.handler import (ContentHandler, feature_external_ges,
                             feature_external_pes, feature_namespaces, property_lexical_handler)
import zipfile
import zlib

from vhcell.archive_window import ArchiveWindow

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://ndownloader.figshare.com/files/51219458'
TOTAL = 581981223
CACHE = Path('/home/ubuntu/.cache/vhcell-ram-schema-v1')
POLICY = 'results/resource_budget_phase_v30.json'
POLICY_SHA = '84ebce7e5233a5649e93f37fc4b6feb4e4b4e093ef8d0056e215d57dc8bef765'
UPR_INVENTORY = 'models/upr_engineering_v2_draft_v1.json'
UPR_INVENTORY_SHA = '27d82168f4557b3f64bc32bc21e3f15fc8917df743c0fa3e3cbedbe1d080a272'
TX_SHA = 'b7930748c5544bfe3bd8508fb15676d77f761175b4737f7056c1b4ba28cd7eee'
EXPORT = 'artifacts/ram_protocol_gates_v1/ERKETG_excelprep.m'
EXPORT_SHA = '4a7ec4a29691b37e5d4b371f65ce3790753c3ba13eb51314194dc5afaea195bc'
SELECTION = 'models/signaling_benchmark_selection.json'
SELECTION_SHA = 'dc87a6d5c7feed6adbb91bca903d98e4abe69c368f510d52dff56a96250f1021'
PREFIX = 'SourceData/SupplementaryData1/'
MEMBERS = {PREFIX+'df_erk_MCF10A.xlsx': 169125053, PREFIX+'df_tx_MCF10A.xlsx': 814611}
LIMITS = dict(code_bytes=106496, private_bytes=192*1024**2, network_A_bytes=2*1024**2,
              network_total_bytes=192*1024**2, inflated_XML_bytes=2*1024**3,
              metadata_XML_bytes=8*1024**2, RSS_bytes=256*1024**2,
              prelaunch_MemAvailable_bytes=6710886400, live_MemAvailable_bytes=6442450944,
              CPU_seconds=180, whole_wall_seconds=240)
BASE_INPUTS = ['scripts/ram_schema_access.py','tests/test_ram_schema_access.py','scripts/run_ram_schema_access.sh',
               'src/vhcell/archive_window.py','src/vhcell/__init__.py',POLICY,
               SELECTION,EXPORT,UPR_INVENTORY,'models/ram_schema_A_draft_v1.json',
               'code_history/ram_schema_A_v1_reverse.patch.gz','results/ram_schema_A_revision_v2.json']
CODE_FILES = [*BASE_INPUTS[:3], 'docs/RAM_SCHEMA_ACCESS_PLAN.md', 'results/ram_schema_pure_tests_red_v1.log',
              'results/ram_schema_completed_v1.json','models/ram_schema_A_draft_v2.json',
              'code_history/ram_schema_A_v1_reverse.patch.gz','results/ram_schema_A_revision_v2.json']
for _stage in 'ABC':
    CODE_FILES += [f'models/ram_schema_{_stage}_draft_v1.json',f'models/ram_schema_{_stage}_v1.json',
                   f'runs/ram_schema_{_stage}_v1.json',f'results/ram_schema_{_stage}_root_review_v1.json',
                   f'results/ram_schema_{_stage}_peer_review_v1.json',
                   f'code_history/review_ram_schema_{_stage}_root_v1.py',
                   f'code_history/review_ram_schema_{_stage}_peer_v1.py']


class AccessError(ValueError):
    """Only stable codes and metadata coordinates may reach a failure receipt."""
    def __init__(self, code, row=None, column=None):
        self.code, self.row, self.column = code, row, column
        super().__init__(code)


def check(condition, code):
    if not condition: raise AccessError(code)


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def canonical(value): return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(path): return json.loads(Path(path).read_text())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs): return None


def publisher_open(request):
    """Bounded manual delegation from the one official endpoint, without bodies."""
    opener = urllib.request.build_opener(NoRedirect())
    for _ in range(4):
        try: return opener.open(request,timeout=30)
        except urllib.error.HTTPError as error:
            location = error.headers.get('Location'); code = error.code; error.close()
            check(code in {301,302,303,307,308} and location is not None,'HTTP_REDIRECT')
            target = urllib.parse.urljoin(request.full_url,location); parts = urllib.parse.urlsplit(target)
            host = (parts.hostname or '').lower()
            check(parts.scheme=='https' and not parts.username and not parts.password and
                  any(host==s or host.endswith('.'+s) for s in ['figshare.com','amazonaws.com']), 'HTTP_REDIRECT_HOST')
            request = urllib.request.Request(target,headers=dict(request.header_items()))
    raise AccessError('HTTP_REDIRECT_COUNT')


class Transport:
    def __init__(self,total,cap,guard,opener=publisher_open,validators=None):
        self.total,self.cap,self.guard,self.opener = total,cap,guard,opener
        self.received = 0; self.requests = []
        self.validators=dict(validators or {});self.missing_validators={'ETag':0,'Last-Modified':0}

    def chunks(self,start,length):
        check(type(start) is int and type(length) is int and 0<=start<start+length<=self.total,'RANGE_BOUNDS')
        check(self.received+length+1<=self.cap,'NETWORK_CAP')
        self.guard()
        request=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{start+length-1}','Accept-Encoding':'identity'})
        response=None;count=0;checksum=hashlib.sha256();complete=False
        try:
            response=self.opener(request)
            check(response.status==206 and response.headers.get('Content-Range')==f'bytes {start}-{start+length-1}/{self.total}'
                  and response.headers.get('Content-Encoding','identity')=='identity'
                  and response.headers.get('Content-Length',str(length))==str(length),'HTTP_RANGE')
            for key in self.missing_validators:
                value=response.headers.get(key)
                if value is None:self.missing_validators[key]+=1
                else:
                    check(len(value)<=256 and self.validators.get(key,value)==value,'HTTP_OBJECT_CHANGED')
                    self.validators[key]=value
            while True:
                chunk=response.read(min(65536,length-count+1))
                if not chunk: break
                self.received+=len(chunk);count+=len(chunk);checksum.update(chunk)
                check(count<=length and self.received<=self.cap,'HTTP_LENGTH')
                self.guard();yield chunk
            check(count==length,'HTTP_LENGTH')
            complete=True
        finally:
            self.requests.append({'start':start,'bytes':length,'received_bytes':count,
                                  'SHA256':checksum.hexdigest(),'complete':complete})
            if response is not None:response.close()

    def fetch(self,start,length): return b''.join(self.chunks(start,length))


def safe_name(name):
    p=PurePosixPath(name)
    check(name and p.parts and not p.is_absolute() and '..' not in p.parts and '\\' not in name and '\0' not in name
          and name in {str(p),str(p)+'/'},'ZIP_NAME')


def inspect_archive(fetch,total,expected):
    # A normal 64KiB footer read could include outcome bytes. This supported
    # domain deliberately requires a zero-comment outer ZIP, without backscan.
    end=fetch(total-22,22)
    check(len(end)==22 and end[:4]==b'PK\x05\x06','ZIP_FOOTER_ZERO_COMMENT_REQUIRED')
    _,disk,cd_disk,n_disk,n,size,offset,comment=struct.unpack('<4s4H2IH',end)
    check(disk==cd_disk==0 and n_disk==n and comment==0,'ZIP_FOOTER')
    boundary=total-22
    original=(n,size,offset)
    # Forced ZIP64 writers may also retain representable fields in the legacy
    # EOCD. Its declared directory end exposes the mandatory metadata gap.
    if n==65535 or size==0xffffffff or offset==0xffffffff or offset+size!=boundary:
        check(offset==0xffffffff or size==0xffffffff or boundary-(offset+size)>=76,'ZIP64_BOUNDARY')
        loc=fetch(boundary-20,20)
        check(loc[:4]==b'PK\x06\x07','ZIP64_LOCATOR')
        _,disk,zpos,disks=struct.unpack('<4sIQI',loc);check(disk==0 and disks==1,'ZIP64_DISKS')
        check(zpos==boundary-76,'ZIP64_FIXED_END_REQUIRED')
        z=fetch(zpos,56)
        check(z[:4]==b'PK\x06\x06','ZIP64_END')
        _,record_size,_,_,disk,cd_disk,n_disk,n,size,offset=struct.unpack('<4sQ2H2I4Q',z)
        check(record_size==44 and disk==cd_disk==0 and n_disk==n and zpos+12+record_size==boundary-20,'ZIP64_BOUNDARY')
        check(all(old==sentinel or old==new for old,new,sentinel in zip(original,(n,size,offset),(65535,0xffffffff,0xffffffff))),'ZIP64_LEGACY_FIELDS')
        boundary=zpos
    check(0<n<=4096 and 0<size<=1024**2 and 0<=offset and offset+size==boundary,'ZIP_DIRECTORY_BOUNDS')
    suffix=fetch(offset,total-offset)
    with zipfile.ZipFile(ArchiveWindow(suffix,offset=offset,total_size=total)) as archive:
        entries=archive.infolist()
    check(len(entries)==n,'ZIP_ENTRY_COUNT')
    names=[x.filename for x in entries]
    check(len(names)==len(set(names)) and len(names)==len(set(x.casefold() for x in names)),'ZIP_DUPLICATE')
    check(set(expected)<=set(names),'ZIP_SELECTED_NAMES')
    ordered=sorted(entries,key=lambda x:x.header_offset)
    check(len({x.header_offset for x in ordered})==len(ordered),'ZIP_OVERLAP')
    found={}; headers=hashlib.sha256()
    for i,info in enumerate(ordered):
        safe_name(info.filename)
        next_header=ordered[i+1].header_offset if i+1<len(ordered) else offset
        check(0<=info.header_offset and info.header_offset+30<=next_header<=offset,'ZIP_HEADER_OFFSET')
        header=fetch(info.header_offset,30)
        sig,version,flags,method,_,_,crc,compressed,expanded,nlen,xlen=struct.unpack('<4s5H3I2H',header)
        check(sig==b'PK\x03\x04' and version<=45 and flags==info.flag_bits and not flags&~(8|2048)
              and method==info.compress_type and method in {0,8} and nlen>0 and nlen+xlen<=4096
              and nlen==len(info.filename.encode('utf-8' if flags&2048 else 'cp437')),'ZIP_LOCAL_HEADER')
        check(info.header_offset+30+nlen+xlen<=next_header,'ZIP_OVERLAP')
        extra=fetch(info.header_offset+30,nlen+xlen)
        check(extra[:nlen]==info.filename.encode('utf-8' if flags&2048 else 'cp437'),'ZIP_LOCAL_NAME')
        local_sizes=[expanded,compressed]; position=0;local_zip64=False
        while position+4<=xlen:
            code,length=struct.unpack_from('<HH',extra,nlen+position);position+=4
            check(position+length<=xlen,'ZIP_EXTRA')
            if code==1:
                # Seekless stdlib writers can retain legacy version/zero size
                # fields while reserving the two ZIP64 descriptor sizes here.
                check(length%8==0 and (not flags&8 or length>=16),'ZIP64_EXTRA');local_zip64=True
                values=iter(struct.unpack('<'+'Q'*(length//8),extra[nlen+position:nlen+position+length]))
                for k in range(2):
                    if local_sizes[k]==0xffffffff: local_sizes[k]=next(values,-1)
            position+=length
        check(position==xlen,'ZIP_EXTRA')
        if flags&8:
            check(crc in {0,info.CRC} and local_sizes[0] in {0,info.file_size}
                  and local_sizes[1] in {0,info.compress_size},'ZIP_DESCRIPTOR_HEADER')
        else: check(crc==info.CRC and local_sizes==[info.file_size,info.compress_size],'ZIP_LOCAL_SIZES')
        start=info.header_offset+30+nlen+xlen;finish=start+info.compress_size
        descriptor=0
        if flags&8:
            wide=local_zip64
            length=20 if wide else 12
            # Read the fixed fields from the known metadata boundary, never
            # first from an untrusted compressed-size-derived finish offset.
            remainder=next_header-finish
            check(remainder in {length,length+4},'ZIP_DESCRIPTOR_BOUNDARY')
            raw=fetch(next_header-length,length)
            check(struct.unpack('<IQQ' if wide else '<III',raw)==(info.CRC,info.compress_size,info.file_size),'ZIP_DESCRIPTOR')
            if remainder==length+4:check(fetch(finish,4)==b'PK\x07\x08','ZIP_DESCRIPTOR_SIGNATURE')
            descriptor=remainder
        check(finish+descriptor<=next_header,'ZIP_OVERLAP')
        headers.update(header+extra)
        if info.filename in expected:
            check(info.file_size==expected[info.filename],'ZIP_MEMBER_SIZE')
            found[info.filename]={'local_header_offset':info.header_offset,'body_start':start,'body_end':finish,
                'compressed_bytes':info.compress_size,'expanded_bytes':info.file_size,'CRC32':info.CRC,
                'compression':method,'flags':flags,'descriptor_bytes':descriptor,
                'local_header_SHA256':hashlib.sha256(header+extra).hexdigest()}
    return {'members':found,'archive_bytes':total,'directory_offset':offset,'directory_bytes':size,
            'directory_suffix_SHA256':hashlib.sha256(suffix).hexdigest(),'all_local_headers_SHA256':headers.hexdigest(),
            'archive_entry_count':n,'whole_archive_MD5_verified':False,'compressed_member_bodies_read':False}


def stream_member(chunks,destination,row,guard):
    count=packed=crc=0;checksum=hashlib.sha256();inflater=zlib.decompressobj(-15) if row['compression']==8 else None
    with (closing(chunks) if hasattr(chunks,'close') else nullcontext(chunks)) as source, \
         os.fdopen(os.open(destination,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as stream:
        for chunk in source:
            packed+=len(chunk);check(packed<=row['compressed_bytes'],'MEMBER_COMPRESSED_LENGTH')
            pending=chunk
            while pending:
                content=inflater.decompress(pending,min(65536,row['expanded_bytes']-count+1)) if inflater else pending
                pending=inflater.unconsumed_tail if inflater else b''
                check(not inflater or not inflater.unused_data,'MEMBER_TRAILING_BYTES')
                count+=len(content);check(count<=row['expanded_bytes'],'MEMBER_EXPANSION')
                crc=zlib.crc32(content,crc);checksum.update(content);stream.write(content);guard()
        check(packed==row['compressed_bytes'] and count==row['expanded_bytes'] and crc==row['CRC32']
              and (not inflater or inflater.eof),'MEMBER_INTEGRITY')
        stream.flush();os.fsync(stream.fileno())
    return {'bytes':count,'SHA256':checksum.hexdigest(),'CRC32':crc}


def internal_target(base,target):
    check(not urllib.parse.urlsplit(target).scheme and not target.startswith('//') and '\\' not in target
          and not any(c in target for c in ['?','#','\0']),'XML_RELATIONSHIP')
    name=posixpath.normpath(target.lstrip('/') if target.startswith('/') else posixpath.join(posixpath.dirname(base),target))
    safe_name(name);return name


def parse_xml(stream,handler,limit,guard,chunk_size=65536):
    parser=xml.sax.make_parser();parser.setFeature(feature_namespaces,True)
    class NoDTD:
        def startDTD(self,*args):raise AccessError('XML_DTD')
        def endDTD(self):pass
        def comment(self,text):pass
        def startCDATA(self):pass
        def endCDATA(self):pass
    parser.setProperty(property_lexical_handler,NoDTD())
    for feature in [feature_external_ges,feature_external_pes]:
        try: parser.setFeature(feature,False)
        except (xml.sax.SAXNotRecognizedException,xml.sax.SAXNotSupportedException): pass
    parser.setContentHandler(handler);count=0;tail=b''
    try:
        while True:
            chunk=stream.read(chunk_size)
            if not chunk: break
            count+=len(chunk);check(count<=limit,'XML_EXPANSION_CAP')
            probe=(tail+chunk).upper();check(b'<!DOCTYPE' not in probe and b'<!ENTITY' not in probe,'XML_DTD')
            tail=probe[-16:];parser.feed(chunk);guard()
        parser.close()
    except AccessError: raise
    except Exception: raise AccessError('XML_PARSE') from None
    return count


def cell_value(kind,text,strings):
    if kind=='s':
        check(re.fullmatch(r'\d{1,9}',text) is not None and int(text) in strings,'XML_HEADER_STRING')
        return strings[int(text)]
    check(kind in {'inlineStr','str','n',''},'XML_METADATA_TYPE');return text


class SheetMetadata(ContentHandler):
    def __init__(self,kind,strings=None):
        super().__init__();check(kind in {'erk','tx'},'XML_SHEET_KIND')
        self.kind=kind;self.strings=strings or {};self.row=0;self.last=0;self.column=None
        self.capture=False;self.in_text=False;self.buffer=[];self.header={};self.cells={};self.groups={}
        self.rows=hashlib.sha256();self.metadata=hashlib.sha256();self.dimension=None

    def startElementNS(self,name,qname,attrs):
        tag=name[1]
        if tag=='dimension':
            value=attrs.get((None,'ref'),'');check(len(value)<=64,'XML_DIMENSION');self.dimension=value
        if tag=='row':
            value=attrs.get((None,'r'),'');check(re.fullmatch(r'\d{1,7}',value) is not None,'XML_ROW_ID')
            self.row=int(value);check(self.row==self.last+1 and self.row<=1048576,'XML_ROW_SEQUENCE')
            self.last=self.row;self.rows.update((value+'\n').encode());self.cells={}
        if tag=='c':
            coordinate=attrs.get((None,'r'),'');match=re.fullmatch(r'([A-Z]{1,3})(\d{1,7})',coordinate)
            check(match is not None and int(match[2])==self.row,'XML_CELL_COORDINATE')
            self.column=match[1];self.capture=self.row==1 or self.kind=='tx'
            if self.kind=='tx':check(self.column in {'A','B','C'},'XML_TX_COLUMN')
            self.buffer=[];self.cell_type=attrs.get((None,'t'),'') if self.capture else None
            if self.capture:check(self.column not in self.cells,'XML_DUPLICATE_CELL')
        if tag=='f' and self.capture:raise AccessError('XML_METADATA_FORMULA',self.row,self.column)
        if tag in {'v','t'}:self.in_text=self.capture

    def characters(self,content):
        # Response <v>, inline strings, shared-string IDs and formula characters
        # are discarded here. They never enter a conversion or retained buffer.
        if self.in_text:
            self.buffer.append(content);check(sum(map(len,self.buffer))<=4096,'XML_METADATA_TOKEN')

    def endElementNS(self,name,qname):
        tag=name[1]
        if tag in {'v','t'}:self.in_text=False
        if tag=='c':
            if self.capture:
                self.cells[self.column]=(self.cell_type,''.join(self.buffer))
                check(len(self.cells)<=1024,'XML_HEADER_COUNT')
            self.capture=False;self.buffer=[]
        if tag=='row':
            if self.row==1:
                self.header=dict(self.cells)
                if self.kind=='tx':
                    check(set(self.header)=={'A','B','C'} and
                          [cell_value(*self.header[c],self.strings) for c in 'ABC']==['Treatment','Well of Origin','Replicate'],'XML_TX_HEADERS')
            elif self.kind=='tx':
                check(set(self.cells)=={'A','B','C'},'XML_TX_ROW')
                treatment,well,rep=[cell_value(*self.cells[c],self.strings) for c in 'ABC']
                check(0<len(treatment)<=256 and '|' not in treatment,'XML_TREATMENT')
                try:
                    w,d=Decimal(well),Decimal(rep)
                    check(w.is_finite() and d.is_finite() and w==int(w) and 0<int(w)<2**31 and d in [1,2,3],'XML_TX_ID')
                except AccessError: raise
                except Exception:raise AccessError('XML_TX_ID') from None
                key=f'{int(d)}|{int(w)}|{treatment}';self.groups[key]=self.groups.get(key,0)+1
                check(len(self.groups)<=4096,'XML_GROUP_CAP')
                self.metadata.update(canonical([self.row-1,treatment,int(w),int(d)])+b'\n')

    def finish(self):
        check(self.last>=1,'XML_EMPTY_SHEET')
        return {'header_cells':self.header,'data_rows':self.last-1,'row_ID_SHA256':self.rows.hexdigest(),
                'dimension_advisory':self.dimension,'groups':self.groups,'ordered_tx_metadata_SHA256':self.metadata.hexdigest()}


class SharedStrings(ContentHandler):
    def __init__(self,selected=None):
        super().__init__();self.selected=selected;self.index=0;self.capture=False;self.in_text=False;self.buffer=[];self.values={}
    def startElementNS(self,name,qname,attrs):
        if name[1]=='si':self.capture=self.selected is None or self.index in self.selected;self.buffer=[]
        if name[1]=='t':self.in_text=self.capture
    def characters(self,text):
        if self.in_text:self.buffer.append(text);check(sum(map(len,self.buffer))<=4096,'XML_STRING_TOKEN')
    def endElementNS(self,name,qname):
        if name[1]=='t':self.in_text=False
        if name[1]=='si':
            if self.capture:self.values[self.index]=''.join(self.buffer)
            self.index+=1;check(self.index<=1048576 and len(self.values)<=65536,'XML_STRING_COUNT')


def positional_pair(erk,tx):
    check(erk['data_rows']==tx['data_rows'] and erk['row_ID_SHA256']==tx['row_ID_SHA256'],'POSITIONAL_ROW_MISMATCH')
    return {'rows':erk['data_rows'],'independent_cell_ID_join':False,'authenticated_positional_pairing':True,
            'export_version_linkage_assumption':True,'source':'same-j loops and same rows mask; Full_cellIDs export commented out'}


def workbook_metadata(path,kind,guard,meter):
    with zipfile.ZipFile(path) as z:
        entries=z.infolist();names=[x.filename for x in entries]
        check(len(names)==len(set(names)) and len(names)==len(set(n.casefold() for n in names)),'INNER_ZIP_DUPLICATE')
        for item in entries:
            safe_name(item.filename)
            check(not item.flag_bits&1 and item.compress_type in {0,8} and 'vbaproject' not in item.filename.lower()
                  and 'externallinks/' not in item.filename.lower(),'INNER_ZIP_UNSUPPORTED')
        def chunks(name,cap):
            info=z.getinfo(name);check(info.file_size<=cap,'XML_DECLARED_CAP')
            with z.open(info) as stream:
                while True:
                    part=stream.read(65536)
                    if not part:break
                    meter[0]+=len(part);check(meter[0]<=LIMITS['inflated_XML_bytes'],'XML_TOTAL_CAP');guard();yield part
        def small(name):
            raw=b''.join(chunks(name,LIMITS['metadata_XML_bytes']))
            check(b'<!DOCTYPE' not in raw.upper() and b'<!ENTITY' not in raw.upper(),'XML_DTD')
            class NoDTD(ET.TreeBuilder):
                def doctype(self,*args):raise AccessError('XML_DTD')
            try:return ET.fromstring(raw,parser=ET.XMLParser(target=NoDTD()))
            except AccessError:raise
            except Exception:raise AccessError('XML_METADATA_PARSE') from None
        small('[Content_Types].xml');root_rel=small('_rels/.rels')
        roots=[r for r in root_rel if r.get('Type','').endswith('/officeDocument')]
        check(len(roots)==1 and roots[0].get('TargetMode')!='External','XML_WORKBOOK_REL')
        book=internal_target('',roots[0].get('Target',''));tree=small(book)
        relpath=posixpath.join(posixpath.dirname(book),'_rels',posixpath.basename(book)+'.rels');relations=small(relpath)
        rels={}
        for r in relations:
            check(r.get('TargetMode')!='External' and r.get('Id') not in rels,'XML_EXTERNAL_OR_DUPLICATE_REL')
            rels[r.get('Id')]=(internal_target(book,r.get('Target','')),r.get('Type',''))
        sheets=[x for x in tree.iter() if x.tag.split('}')[-1]=='sheet'];check(len(sheets)==1,'XML_SHEET_COUNT')
        sheet=sheets[0];rid=next((v for k,v in sheet.attrib.items() if k.endswith('}id')),None)
        check(rid in rels and rels[rid][1].endswith('/worksheet'),'XML_SHEET_REL')
        sheetpath=rels[rid][0]
        strings=[name for name,t in rels.values() if t.endswith('/sharedStrings')];check(len(strings)<=1,'XML_STRINGS_REL')
        def get_strings(selected):
            if not strings:return {}
            handler=SharedStrings(selected)
            # Generator adapter avoids buffering a complete worksheet/XML member.
            class Stream:
                def __init__(self,source):self.source=iter(source)
                def read(self,size):return next(self.source,b'')
            parse_xml(Stream(chunks(strings[0],LIMITS['metadata_XML_bytes'])),handler,LIMITS['metadata_XML_bytes'],guard)
            return handler.values
        string_map=get_strings(None) if kind=='tx' else {}
        handler=SheetMetadata(kind,string_map)
        class Stream:
            def __init__(self,source):self.source=iter(source)
            def read(self,size):return next(self.source,b'')
        parse_xml(Stream(chunks(sheetpath,LIMITS['inflated_XML_bytes'])),handler,LIMITS['inflated_XML_bytes'],guard)
        facts=handler.finish()
        if kind=='erk':
            selected=set()
            for typ,text in facts['header_cells'].values():
                if typ=='s':check(re.fullmatch(r'\d{1,9}',text) is not None,'XML_HEADER_STRING');selected.add(int(text))
            string_map=get_strings(selected)
        columns=sorted(facts.pop('header_cells').items(),key=lambda pair:(len(pair[0]),pair[0]))
        headers=[cell_value(typ,text,string_map) for col,(typ,text) in columns]
        check(len(headers)==len(set(headers)) and all(0<len(x)<=256 for x in headers),'XML_HEADERS')
        check(headers==['Treatment','Well of Origin','Replicate'] if kind=='tx' else len(headers)==190,'XML_EXPECTED_HEADERS')
        if kind=='erk':
            labels=[re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*?)([0-9]+)',x) for x in headers]
            positions=[]
            for column,_ in columns:
                number=0
                for letter in column:number=26*number+ord(letter)-64
                positions.append(number)
            check(all(typ in {'s','inlineStr','str'} for col,(typ,text) in columns)
                  and all(labels) and len({x[1] for x in labels})==1
                  and [int(x[2]) for x in labels]==positions==list(range(1,191)),'XML_FRAME_HEADER_FORMAT')
        facts.update(headers=headers,sheet_name=sheet.get('name'),sheet_path=sheetpath,inner_opened_XML_CRC_verified=True,
                     response_characters_discarded_without_interpretation=kind=='erk')
        return facts


def cache_usage():
    if not CACHE.exists():check(not CACHE.is_symlink(),'CACHE_ALIAS');return 0,0
    check(not CACHE.is_symlink() and CACHE.resolve()==CACHE and CACHE.stat().st_uid==1000
          and stat.S_IMODE(CACHE.stat().st_mode)==0o700,'CACHE_DIRECTORY')
    logical=0;allocated=CACHE.stat().st_blocks*512
    for f in CACHE.iterdir():
        st=f.lstat();check(stat.S_ISREG(st.st_mode) and st.st_uid==1000 and st.st_nlink==1
                           and stat.S_IMODE(st.st_mode)==0o600,'CACHE_FILE')
        logical+=st.st_size;allocated+=st.st_blocks*512
    check(max(logical,allocated)<=LIMITS['private_bytes'],'CACHE_CAP');return logical,allocated


def inventory_remaining(root,names,cap):
    """Credit only exact owned project paths from an authenticated other phase."""
    root=Path(root).resolve();check(type(cap) is int and cap>0 and isinstance(names,list)
                                 and len(names)==len(set(names)),'OTHER_PHASE_INVENTORY')
    present=0
    for name in names:
        safe_name(name);path=root/name
        check(not path.is_symlink() and path.resolve()==path,'OTHER_PHASE_ALIAS')
        if path.exists():
            check(stat.S_ISREG(path.stat().st_mode),'OTHER_PHASE_FILE');present+=path.stat().st_size
    check(present<=cap,'OTHER_PHASE_CAP');return cap-present,present


def other_reservation(policy):
    check(digest(ROOT/UPR_INVENTORY)==UPR_INVENTORY_SHA,'OTHER_PHASE_PIN')
    other=read(ROOT/UPR_INVENTORY);names=other['phase_files'];cap=other['limits']['complete_phase_bytes']
    check(other.get('schema')=='upr_engineering_plan_v2' and cap==262144
          and not set(names)&set(CODE_FILES),'OTHER_PHASE_INVENTORY')
    phases=policy['open_phases'];key='upr_engineering_reference_v2'
    check(phases[key]['maximum_complete_project_bytes']==cap,'OTHER_PHASE_CAP')
    remaining,present=inventory_remaining(ROOT,names,cap)
    total=remaining+sum(x['remaining_bytes'] for name,x in phases.items() if name not in {key,'ram_schema_v1'})
    return total,{'path':UPR_INVENTORY,'SHA256':UPR_INVENTORY_SHA,'files':len(names),'cap_bytes':cap,
                  'present_bytes':present,'remaining_bytes':remaining}


def resources(prelaunch=False,pending=0):
    policy=read(ROOT/POLICY);check(digest(ROOT/POLICY)==POLICY_SHA,'RESOURCE_POLICY_PIN')
    code=sum((ROOT/n).stat().st_size for n in CODE_FILES if (ROOT/n).is_file())+pending
    check(code<=LIMITS['code_bytes'],'CODE_CAP')
    logical,allocated=cache_usage();private_remaining=LIMITS['private_bytes']-max(logical,allocated)
    others,credit=other_reservation(policy)
    future=LIMITS['code_bytes']-code+others+policy['reserved_future_output_bytes']
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    free=shutil.disk_usage(ROOT).free
    check(project+pending+future<1024**3,'PROJECT_CAP')
    # Reserve the full other private1MiB UPR allowance, without crediting its WIP.
    check(free-pending-future-private_remaining-1024**2>=1024**3,'FILESYSTEM_FLOOR')
    memory=next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    rss=next(int(row.split()[1])*1024 for row in Path('/proc/self/status').read_text().splitlines() if row.startswith('VmRSS:'))
    check(memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes'] and rss<=LIMITS['RSS_bytes'],'MEMORY_FLOOR_OR_RSS')
    return dict(code_bytes=code,project_bytes=project,root_free_bytes=free,MemAvailable_bytes=memory,
                RSS_bytes=rss,private_logical_bytes=logical,private_allocated_bytes=allocated,other_phase_credit=credit)


def require_plan(plan):
    check(plan.get('schema')=='ram_schema_access.v1' and plan.get('status')=='FROZEN_ROOT_REVIEWED','FROZEN_PLAN_REQUIRED')
    check(plan.get('stage') in ('A','B','C') and plan.get('url')==URL and plan.get('archive_bytes')==TOTAL
          and plan.get('members')==MEMBERS and plan.get('limits')==LIMITS and plan.get('numeric_response_access') is False,'EXACT_ACCESS_CONTRACT')
    check(set(plan.get('input_SHA256',{}))==set(BASE_INPUTS),'INPUT_PIN_SET')
    check(plan['input_SHA256'].get(EXPORT)==EXPORT_SHA and plan['input_SHA256'].get(SELECTION)==SELECTION_SHA
          and plan['input_SHA256'].get(UPR_INVENTORY)==UPR_INVENTORY_SHA,'FIXED_PROVENANCE_PINS')
    names={f'results/ram_schema_{plan["stage"]}_{kind}_review_v1.json' for kind in ['root','peer']}
    check(set(plan.get('approval_SHA256',{}))==names,'BOTH_REVIEWS_REQUIRED')
    check((plan['stage']=='A' and plan.get('prior_receipt') is None) or
          (plan['stage']!='A' and isinstance(plan.get('prior_receipt'),dict)),'PRIOR_STAGE_GATE')


def authenticate(plan,expected,path):
    check(digest(path)==expected,'PROTOCOL_PIN');require_plan(plan)
    for name,h in {**plan['input_SHA256'],**plan['approval_SHA256']}.items():check(digest(ROOT/name)==h,'INPUT_PIN')
    for name in plan['approval_SHA256']:check(read(ROOT/name).get('passed') is True,'REVIEW_FAILED')
    if plan['stage']!='A':prior(plan,'A' if plan['stage']=='B' else 'B')


def prior(plan,stage):
    item=plan['prior_receipt'];path=ROOT/f'runs/ram_schema_{stage}_v1.json'
    check(item.get('path')==str(path.relative_to(ROOT)) and digest(path)==item.get('SHA256'),'PRIOR_STAGE_PIN')
    record=read(path);check(record.get('passed') is True and record.get('stage')==stage,'PRIOR_STAGE_FAILED');return record


def run(path,expected):
    path=Path(path);plan=read(path);authenticate(plan,expected,path)
    os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_CPU,(180,180));resource.setrlimit(resource.RLIMIT_AS,(256*1024**2,256*1024**2))
    os.umask(0o077);before=resources(True);stage=plan['stage'];output=ROOT/f'runs/ram_schema_{stage}_v1.json'
    check(not output.exists() and not output.is_symlink(),'FRESH_OUTPUT_REQUIRED')
    started=time.monotonic();last=[0.]
    def guard():
        check(time.monotonic()-started<235,'WORK_WALL')
        if time.monotonic()-last[0]>=.5:resources();authenticate(plan,expected,path);last[0]=time.monotonic()
    transport=None
    record={'passed':False,'stage':stage,'protocol_SHA256':expected,'input_SHA256':plan['input_SHA256'],
            'resources_before':before,'failure':None,'numeric_response_values_interpreted':False,'model_or_score_calls':0}
    try:
        if stage=='A':
            check(not CACHE.exists() and not CACHE.is_symlink(),'FRESH_CACHE_REQUIRED')
            transport=Transport(TOTAL,LIMITS['network_A_bytes'],guard)
            record['outer']=inspect_archive(transport.fetch,TOTAL,MEMBERS)
            record.update(network_bytes=transport.received,range_count=len(transport.requests),
                          ranges_SHA256=hashlib.sha256(canonical(transport.requests)).hexdigest(),opaque_outcome_bytes_acquired=False)
        elif stage=='B':
            a=prior(plan,'A');check(plan.get('frozen_outer_members')==a['outer']['members'],'FROZEN_MEMBER_RANGES')
            need=sum(x['compressed_bytes']+1 for x in a['outer']['members'].values())
            check(need+a['network_bytes']<=LIMITS['network_total_bytes'],'FROZEN_NETWORK_CAP')
            check(not CACHE.exists() and not CACHE.is_symlink() and CACHE.parent.resolve()==CACHE.parent
                  and CACHE.parent.stat().st_uid==1000,'FRESH_CACHE_REQUIRED');CACHE.mkdir(mode=0o700)
            transport=Transport(TOTAL,LIMITS['network_total_bytes']-a['network_bytes'],guard,
                                validators=a.get('HTTP_object_validators',{}));stored={}
            for name,row in a['outer']['members'].items():
                destination=CACHE/PurePosixPath(name).name;partial=destination.with_suffix('.xlsx.partial')
                saved=stream_member(transport.chunks(row['body_start'],row['compressed_bytes']),partial,row,guard)
                if name.endswith('df_tx_MCF10A.xlsx'):check(saved['SHA256']==TX_SHA,'TX_ORIGINAL_SHA256')
                partial.rename(destination);stored[name]={**saved,'path':str(destination)}
            record.update(workbooks=stored,network_bytes=transport.received,prior_A_SHA256=plan['prior_receipt']['SHA256'],
                          range_count=len(transport.requests),ranges_SHA256=hashlib.sha256(canonical(transport.requests)).hexdigest(),
                          opaque_outcome_bytes_acquired=True,compressed_outer_copy_retained=False)
        else:
            b=prior(plan,'B');stored=b['workbooks'];meter=[0];facts={}
            for name,expected_file in stored.items():
                f=CACHE/PurePosixPath(name).name
                check(str(f)==expected_file['path'] and f.stat().st_size==expected_file['bytes'] and digest(f)==expected_file['SHA256'],'OPAQUE_WORKBOOK_PIN')
                facts['tx' if name.endswith('df_tx_MCF10A.xlsx') else 'erk']=workbook_metadata(f,'tx' if name.endswith('df_tx_MCF10A.xlsx') else 'erk',guard,meter)
            encoded=canonical(facts)+b'\n';check(len(encoded)<=LIMITS['metadata_XML_bytes'],'STRUCTURAL_METADATA_CAP')
            destination=CACHE/'structural_metadata.json'
            with os.fdopen(os.open(destination,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as stream:
                stream.write(encoded);stream.flush();os.fsync(stream.fileno())
            compact={kind:{**{k:v for k,v in f.items() if k not in {'groups','headers'}},
                           'header_count':len(f['headers']),
                           'ordered_headers_SHA256':hashlib.sha256(canonical(f['headers'])).hexdigest()}
                     for kind,f in facts.items()}
            record.update(metadata=compact,
                          structural_metadata={'path':str(destination),'bytes':len(encoded),'SHA256':digest(destination)},
                          pairing=positional_pair(facts['erk'],facts['tx']),inflated_XML_bytes=meter[0],
                          opaque_outcome_bytes_acquired=True,prior_B_SHA256=plan['prior_receipt']['SHA256'])
        guard();authenticate(plan,expected,path);record['resources_after']=resources();record['passed']=True
    except Exception as error:
        record['failure']={'code':error.code if isinstance(error,AccessError) else 'UNEXPECTED_FAILURE',
                           'row':getattr(error,'row',None),'column':getattr(error,'column',None)}
        # Never stringify XML/HTTP exceptions or print original response chunks.
    if transport is not None:
        record.update(network_bytes=transport.received,range_count=len(transport.requests),
                      ranges_SHA256=hashlib.sha256(canonical(transport.requests)).hexdigest(),
                      HTTP_object_validators=transport.validators,missing_HTTP_validator_responses=transport.missing_validators)
    if not record['passed'] and stage!='A':
        try:
            logical,allocated=cache_usage()
            record['failure_cache_inventory']={'logical_bytes':logical,'allocated_bytes':allocated,'files':
                [[p.name,p.stat().st_size,digest(p)] for p in sorted(CACHE.iterdir())] if CACHE.exists() else []}
        except Exception as error:
            record['failure_cache_inventory']={'failure_code':error.code if isinstance(error,AccessError) else 'CACHE_INVENTORY_FAILED'}
    record.update(elapsed_seconds=time.monotonic()-started,producer_SHA256=digest(__file__))
    body=canonical(record)+b'\n'
    try:resources(pending=len(body))
    except Exception as error:
        record['passed']=False
        record['post_resource_failure']={'code':error.code if isinstance(error,AccessError) else 'UNEXPECTED_RESOURCE_FAILURE'}
        body=canonical(record)+b'\n'
    # Preserve the primary failure when a post-resource prediction also fails,
    # while keeping the actual project/free hard bounds and the phase cap.
    check(sum((ROOT/n).stat().st_size for n in CODE_FILES if (ROOT/n).is_file())+len(body)<=LIMITS['code_bytes'],'FAILURE_RECEIPT_CODE_CAP')
    check(sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+len(body)<1024**3
          and shutil.disk_usage(ROOT).free-len(body)>=1024**3,'FAILURE_RECEIPT_HARD_FLOOR')
    with output.open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':record['passed'],'stage':stage,'receipt_SHA256':digest(output),'failure':record['failure']}))
    return int(not record['passed'])


def prepare(stage,destination,prior_path=None):
    check(stage in ('A','B','C'),'STAGE')
    check(digest(ROOT/EXPORT)==EXPORT_SHA and digest(ROOT/SELECTION)==SELECTION_SHA
          and digest(ROOT/UPR_INVENTORY)==UPR_INVENTORY_SHA,'FIXED_PROVENANCE_PINS')
    plan={'schema':'ram_schema_access.v1','status':'DRAFT','stage':stage,'url':URL,'archive_bytes':TOTAL,
          'members':MEMBERS,'limits':LIMITS,'numeric_response_access':False,'approval_SHA256':{},'prior_receipt':None,
          'input_SHA256':{n:digest(ROOT/n) for n in BASE_INPUTS}}
    if stage!='A':
        previous='A' if stage=='B' else 'B';check(prior_path==f'runs/ram_schema_{previous}_v1.json','PRIOR_PATH')
        plan['prior_receipt']={'path':prior_path,'SHA256':digest(ROOT/prior_path)}
        record=prior(plan,previous)
        if stage=='B':plan['frozen_outer_members']=record['outer']['members']
    destination=Path(destination);version='v2' if stage=='A' else 'v1'
    check(destination==ROOT/f'models/ram_schema_{stage}_draft_{version}.json','DRAFT_PATH')
    body=canonical(plan)+b'\n';resources(True,pending=len(body))
    with destination.open('xb') as stream:stream.write(body)
    print(json.dumps({'DRAFT_SHA256':digest(destination),'stage':stage,'network_or_target_parser_calls':0}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',choices=list('ABC'));group.add_argument('--run')
    parser.add_argument('--output');parser.add_argument('--prior');parser.add_argument('--sha256');args=parser.parse_args()
    if args.prepare:prepare(args.prepare,args.output,args.prior)
    else:raise SystemExit(run(args.run,args.sha256))
