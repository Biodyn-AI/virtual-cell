"""Inspect XLSX structure and first-row text headers without exposing assay values."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

RID='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'


def header_text(text):
    if re.search('[a-zA-Z]',text) and len(text)<=180:
        try:
            float(text)
        except ValueError:
            return text
    return None


def first_row(stream):
    """Stop parsing immediately after the first row closes."""
    parser=ET.XMLPullParser(events=['end'])
    size=0
    prefix=b''
    while chunk:=stream.read(4096):
        size+=len(chunk)
        if size>2_000_000:
            raise ValueError('No initial row within header budget')
        prefix+=chunk
        end=prefix.find(b'</row>')
        if end!=-1:
            parser.feed(prefix[:end+6])
            return list(parser.read_events())
        parser.feed(prefix[:-6])
        prefix=prefix[-6:]
    return []


def inspect(workbook):
    sheets={}
    need={}
    with ZipFile(workbook) as archive:
        root=ET.fromstring(archive.read('xl/workbook.xml'))
        paths={r.get('Id'):r.get('Target') for r in ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
        for entry in root.findall('.//{*}sheet'):
            name=entry.get('name')
            path=posixpath.normpath(posixpath.join('xl',paths[entry.get(RID)])).lstrip('/')
            if not path.startswith('xl/worksheets/') or name in sheets:
                raise ValueError('Unexpected workbook layout')
            headers={}
            sheets[name]={'range':None,'headers':headers}
            with archive.open(path) as stream:
                events=first_row(stream)
            for _,element in events:
                if element.tag.split('}')[-1]=='dimension':
                    sheets[name]['range']=element.get('ref')
                if element.tag.split('}')[-1]!='row' or element.get('r')!='1':
                    continue
                for cell in element.findall('{*}c'):
                    ref=cell.get('r','')
                    if not re.fullmatch('[A-Z]+1',ref) or cell.find('{*}f') is not None:
                        continue
                    if cell.get('t')=='s':
                        index=int(cell.findtext('{*}v'))
                        need.setdefault(index,[]).append((name,ref))
                    elif cell.get('t')=='inlineStr':
                        label=header_text(''.join(cell.itertext()))
                        if label:
                            headers[ref]=label
        if need:
            idx=0
            with archive.open('xl/sharedStrings.xml') as strings:
                for _,item in ET.iterparse(strings,events=['end']):
                    if item.tag.split('}')[-1]!='si':
                        continue
                    if idx in need:
                        label=header_text(''.join(item.itertext()))
                        for sheet,ref in need.pop(idx):
                            if label:
                                sheets[sheet]['headers'][ref]=label
                    if not need:
                        break
                    item.clear()
                    idx+=1
            if need:
                raise ValueError('Missing header references')
    return sheets


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook',type=Path)
    args=parser.parse_args()
    with args.workbook.open('rb') as f:
        digest=file_digest(f,'sha256').hexdigest()
    print(json.dumps({'sha256':digest,'sheets':inspect(args.workbook)},indent=2))
