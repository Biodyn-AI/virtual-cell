"""Rebuild each drug–dose registry from the published experimental design, before reading outcomes."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import subprocess

from bs4 import BeautifulSoup
import pandas as pd

from human_coupling_v3 import digest, drug_key


def doses(source):
    published={d['drug'] for d in csv.DictReader((source/'newCiPA.csv').open())};tables={}
    blinova=subprocess.check_output(['pdftotext','-layout','-f','3','-l','3',str(source/'Blinova_supplement.pdf'),'-'],text=True);initial={}
    for line in blinova.splitlines():
        cells=re.split(r'\s{2,}',line.strip())
        if len(cells)==7 and cells[-1] in ('log','1/2 log'):
            initial[drug_key(cells[0])]=list(map(float,cells[2:6]))
    tables['design_um.json']=initial
    doc=BeautifulSoup((source/'Lu_calcium_article.html').read_bytes(),'html.parser');calcium={}
    for cells in pd.read_html(io.StringIO(str(doc.select_one('#kfz102-T1 table'))))[0].itertuples(index=False,name=None):
        name=cells[1].lower().replace(' ','').replace(',','').replace('-','');name='sotalol' if name.endswith('sotalol') else name;calcium[name]=list(map(float,cells[-4:]))
    tables['calcium_design_um.json']=calcium
    pan={};content=subprocess.check_output(['pdftotext','-layout','-f','1','-l','2',str(source/'Supplementary_Data2.pdf'),'-'],text=True)
    for line in content.splitlines():
        cells=line.split()
        if len(cells)<5 or cells[0] not in ('H','I','L','Non') or cells[1].lower() not in published:continue
        match=re.search(r'(\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)+)',line)
        if not match:raise ValueError(line)
        pan[cells[1].lower()]=list(map(float,match.group().replace(' ','').split('/')))
    tables['pan_design_um.json']=pan
    if set(initial)!=set(calcium) or len(initial)!=28 or set(pan)!=published:raise ValueError('Experimental registries do not match stable drug names')
    receipt={}
    for name,rows in tables.items():
        text=json.dumps(rows,indent=2)+'\n';path=source/name
        if path.exists() and path.read_text()!=text:raise ValueError('Frozen registry would change: '+name)
        if not path.exists():path.write_text(text)
        receipt[name]={'sha256':digest(path),'drugs':len(rows),'doses':sum(map(len,rows.values()))}
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);print(json.dumps(doses(p.parse_args().source),indent=2))
