"""Independently replay gastric phenotypes and rankings from the publisher workbook using the standard library."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

URL='https://pmc-oa-opendata.s3.amazonaws.com/PMC12354852.1/41467_2025_62818_MOESM3_ESM.xlsx'


def midranks(values):
    ordered=sorted(range(len(values)),key=values.__getitem__);out=[None]*len(values);i=0
    while i<len(values):
        j=i+1
        while j<len(values) and values[ordered[i]]==values[ordered[j]]:j+=1
        for k in ordered[i:j]:out[k]=(i+j+1)/2
        i=j
    return out


def replay(payload,workbook):
    with zipfile.ZipFile(io.BytesIO(workbook)) as z:
        names=[''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('{*}si')]
        sheet=ET.fromstring(z.read('xl/worksheets/sheet5.xml'));target={};experiments={}
        for row in sheet.findall('.//{*}row'):
            if int(row.get('r'))<=2:continue
            v={}
            for cell in row.findall('{*}c'):
                x=cell.find('{*}v')
                if x is None:continue
                typ=cell.get('t');value=x.text
                col=''.join(c for c in cell.get('r') if c.isalpha());v[col]=names[int(value)] if typ=='s' else (bool(int(value)) if typ=='b' else float(value))
            if 'A' in v and not v['A'].startswith('pseudo_'):target[v['A']]=(v['C'],v['D'] and v['C']<0)
            if 'F' in v and 'I' in v and 'O' in v:experiments[v['F']]=(v['I'],v['O'])
    out={}
    for key,table in payload.items():
        genes=table['genes'];targets=[target[g][0] for g in genes];defect=[target[g][1] for g in genes];pos=sum(defect);neg=len(genes)-pos
        rows=[targets]+[[experiments[g][q] for g in genes] for q in (0,1)]
        for method,samples in table['predictions'].items():
            for identifier,p in samples.items():
                ranks=midranks(p);nominated=set(sorted(range(len(genes)),key=p.__getitem__)[:100]);rejects=midranks([-x for x in p]);auc=(sum(r for r,h in zip(rejects,defect) if h)-pos*(pos+1)/2)/(pos*neg)
                for name,y in zip(('consensus','replicate1','replicate2'),rows):
                    observed=set(sorted(range(len(genes)),key=y.__getitem__)[:100]);rho=statistics.correlation(ranks,midranks(y)) if len(set(p))>1 else None
                    out['/'.join((key,method,identifier,name))]={'spearman':rho,'top_overlap':len(nominated&observed),'defect_auroc':auc}
    return dict(raw_workbook_sha256=hashlib.sha256(workbook).hexdigest(),real_targets=len(target),comparisons=out)


def pack(study,output):
    import numpy as np
    from organoid_trplet_score import axis_map
    all_methods={}
    with np.load(study/'empirical.npz') as b:
        ids=b['ids'];all_methods.update({name:(b['genes'],v) for name,v in zip(b['methods'],b['values'])})
    with np.load(study/'weke/native-forecasts.npz') as b:
        all_methods['WEKE_effect']=(b['genes'],b['original_effect']);all_methods['WEKE_essentiality_probability']=(b['genes'],-b['original_p'])
    with np.load(study/'trplet/canonical/new_organoid_predictions.npz') as b:all_methods['TrPLet']=(b['genes'],b['p'])
    with np.load(study/'nomination_fresh_gastric.npz') as b:
        for k in ('broad_individual','broad_static'):all_methods['nomination_'+k]=(b['genes'],-b[k])
    envelope={}
    for key,record in json.loads((study/'scores.json').read_text())['panels'].items():
        genes=record['genes'];p={}
        for m in record['results']:
            axis,vals=all_methods[m];cols=axis_map(axis,genes);p[m]={str(i):row[cols].tolist() for i,row in zip(ids,vals)}
        envelope[key]={'genes':genes,'predictions':p}
    output.write_bytes(gzip.compress(json.dumps(envelope,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='pack':pack(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        packet=json.loads(gzip.decompress(sys.stdin.buffer.read()));original=urllib.request.urlopen(URL,timeout=35).read()
        print(json.dumps(replay(packet,original),separators=(',',':')))
