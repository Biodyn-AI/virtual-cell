"""Read the original glioma Excel tables from OOXML for an independent verification."""
import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile


def physical_rows(payload,sheet):
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        workbook=ET.fromstring(z.read('xl/workbook.xml'));rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        node=next(s for s in workbook.findall('.//{*}sheet') if s.get('name')==sheet)
        rel=next(v for k,v in node.attrib.items() if k.endswith('}id'))
        target=next(p.get('Target') for p in rels if p.get('Id')==rel)
        location=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl',target))
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            shared=[''.join(t.text or '' for t in s.findall('.//{*}t')) for s in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('{*}si')]
        with z.open(location) as stream:
            for _,row in ET.iterparse(stream,events=('end',)):
                if not row.tag.endswith('}row'):continue
                values={}
                for c in row.findall('{*}c'):
                    typ=c.get('t');v=c.find('{*}v')
                    if typ=='inlineStr':value=''.join(s.text or '' for s in c.findall('.//{*}t'))
                    elif v is None or v.text is None:continue
                    elif typ=='s':value=shared[int(v.text)]
                    elif typ=='b':value=bool(int(v.text))
                    elif typ in ('str','e'):value=v.text
                    else:value=float(v.text)
                    column=0
                    for letter in re.match(r'[A-Z]+',c.get('r')).group():column=26*column+ord(letter)-64
                    values[column]=value
                yield values
                row.clear()


def pack(study,out):
    import json
    import numpy as np
    from fresh_organoid_glioma_score import load_forecasts
    from organoid_trplet_score import axis_map
    ids,bank=load_forecasts(study)
    packets={};manifest=[]
    for source,file,sheet,header in [('macleod_focused','assay_macleod_s4.xlsx','GBM5K_qBF',2),('richards_normalized','assay_richards_s9.xlsx','Sheet1',1)]:
        scores=json.loads((study/f'scores_{source}.json').read_text())
        for label in ('neoplastic_all_models','neoplastic_expanded','culture_all_models','culture_expanded'):
            b=scores['panels'][label];ranked=sorted(b['methods'],key=lambda name:-b['methods'][name]['mean_rho'])
            keep={'anchored_433','static_433','CNS_selected_ranking','CNS_training_mean','GB_training_mean','WEKE_essentiality_probability','nomination_broad_individual','nomination_broad_static',*ranked[:3]}
            if 'TrPLet' in b['methods']:keep.add('TrPLet')
            names=sorted(keep);key=source+'__'+label
            qrows=axis_map(ids,[label.split('_')[0]+'_'+d for d in b['patients']])
            packets[key]=np.stack([bank[name][1][np.ix_(qrows,axis_map(bank[name][0],b['genes']))] for name in names])
            manifest.append(dict(key=key,methods=names,donors=b['patients'],genes=b['genes'],file=file,sheet=sheet,header=header))
    packets['manifest']=np.array(json.dumps(manifest));np.savez_compressed(out,**packets)


def ranks(x):
    import numpy as np
    _,indices,counts=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[indices]


def replay(packet,source_folder):
    import hashlib
    import json
    import numpy as np
    with np.load(packet) as b:
        meta=json.loads(str(b['manifest']));tables={};out={};hashes={}
        for d in meta:
            fname=d['file']
            if fname not in tables:
                raw=(source_folder/fname).read_bytes();hashes[fname]=hashlib.sha256(raw).hexdigest();r=iter(physical_rows(raw,d['sheet']))
                for _ in range(d['header']):header=next(r)
                columns={str(v).removesuffix('_L'):k for k,v in header.items() if isinstance(v,str) and re.fullmatch(r'(?:G|BT)[0-9]+(?:_L)?',v)}
                entries={}
                for row in r:
                    g=row.get(1)
                    if g:entries[g]={donor:-float(row[c]) for donor,c in columns.items() if c in row and str(row[c])!='NA'}
                tables[fname]=entries
            truth=np.array([[tables[fname][g][patient] for g in d['genes']] for patient in d['donors']])
            observed=np.stack([ranks(v) for v in truth]);marker={}
            t=min(100,len(d['genes']))
            def fractional_order(v):
                boundary=sorted(v)[t-1];strict=v<boundary;ties=v==boundary
                return strict.astype(float)+ties*((t-sum(strict))/sum(ties))
            tops=np.stack([fractional_order(row) for row in truth])
            for name,p in zip(d['methods'],b[d['key']]):
                per=[float(np.corrcoef(y,ranks(q))[0,1]) for y,q in zip(observed,p)]
                top=[float(a@fractional_order(q)) for a,q in zip(tops,p)]
                good=0.;n=0
                for i in range(len(p)):
                    for j in range(i):
                        direction=np.sign(truth[i]-truth[j]);match=np.sign(p[i]-p[j]);use=direction!=0
                        n+=int(use.sum());good+=int(np.sum((direction==match)&use))+.5*np.sum((match==0)&use)
                marker[name]=dict(per_donor_rho=per,per_donor_top_overlap=top,donor_concordance=good/n)
            out[d['key']]=marker
    return dict(raw_source_sha256=hashes,comparisons=out)


if __name__=='__main__':
    import argparse
    import json
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['pack','replay']);p.add_argument('first',type=Path);p.add_argument('second',type=Path)
    args=p.parse_args()
    if args.stage=='pack':pack(args.first,args.second)
    else:print(json.dumps(replay(args.first,args.second),separators=(',',':')))
