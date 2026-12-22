"""Stage-one public annotation inventory for historical MCF10A activity comparisons."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

GROSS=('https://raw.githubusercontent.com/cerdem12/MOBILE/'
       'ed4372f4856aa1eb1babe8bcd684fee966d62a42/data/rawfiles/MDD_RPPA_Level4.csv')
GROSS_PIN='5fac2f048921e384be2a582da4d140dad00077d89c375ba10e3529fcaafd760b'
HILLIS='https://pmc-oa-opendata.s3.amazonaws.com/PMC11588116.1/pnas.2413837121.sd01.xlsx'


def labels(raw):
    header,*body=raw.splitlines()
    fields=next(csv.reader([header.decode('utf-8-sig')],strict=True))
    if fields[0]!='antibody' or len(set(fields))!=len(fields):
        raise ValueError('Different Gross columns')
    names=[]
    for line in body:
        prefix,sep,_=line.partition(b',')
        if not sep or prefix.count(b'"') not in (0,2):
            raise ValueError('Ambiguous antibody field')
        names.append(next(csv.reader([prefix.decode()],strict=True))[0])
    return fields,names


def headers(raw):
    """Only decode text cells from the first row and survey sheet names."""
    with ZipFile(BytesIO(raw)) as archive:
        book=ET.fromstring(archive.read('xl/workbook.xml'))
        sheets=[s.get('name') for s in book.findall('.//{*}sheet')]
        contents=ET.fromstring(archive.read('xl/sharedStrings.xml'))
        inventory={}
        for i,sheet in enumerate(sheets,1):
            with archive.open(f'xl/worksheets/sheet{i}.xml') as stream:
                row=next(el for _,el in ET.iterparse(stream) if el.tag.endswith('}row'))
            indices=[int(cell.findtext('{*}v')) for cell in row if cell.get('t')=='s']
            inventory[sheet]=[''.join(contents[idx].itertext()) for idx in indices]
        return inventory


def download(url):
    with urlopen(url,timeout=40) as response:
        payload=response.read(500001)
    if len(payload)>500000:
        raise ValueError('Unexpected public table size')
    return payload


def inventory(out):
    gross=download(GROSS)
    hillis=download(HILLIS)
    if sha256(gross).hexdigest()!=GROSS_PIN:
        raise ValueError('Unrecognized public RPPA matrix')
    columns,antibodies=labels(gross)
    metadata=dict(gross=dict(source=GROSS,sha256=GROSS_PIN,antibodies=antibodies,columns=columns),
                  hillis=dict(source=HILLIS,sha256=sha256(hillis).hexdigest(),headers=headers(hillis)))
    with out.open('x') as stream:
        json.dump(metadata,stream,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    inventory(parser.parse_args().out)
