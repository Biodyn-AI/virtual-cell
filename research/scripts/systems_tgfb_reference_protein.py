"""Private study 652 assay extractor. Use only after approval and forecast freeze."""
import argparse
import csv
from io import BytesIO,TextIOWrapper
import json
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from scripts.systems_tgfb_reference import (EV1, PLAN, ROOT, align, axis, embl, require,
                                             sha, strings, write_json)

BUNDLE='85cfaf6630952dfc52c549eb936d54f7d03d6a3b8006118e697780067df61e62'
WCP='b7f656e4e452cf7518ea6f08aa4b927453f56b2828307747f5e514a1f8f8ae49'
MAXQUANT='ee2a44593af494f996b3a2505aa783604c63d674765d62891449f7986cc2dd5d'
RID='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'


def require_freeze(receipt,pin):
    require(sha(receipt)==pin and len(pin)==64,'Forecast receipt mismatch')
    require(bool(json.loads(receipt.read_bytes())),'Empty forecast receipt')


def single(label):
    members={s.strip() for s in label.split(';') if s.strip()}
    return next(iter(members)) if len(members)==1 else None


def slot_pairs(headings,slots):
    require([headings[k] for k in ('A','B','E','H')]==['Gene.names','Control','4 hours','Day 1'],
            'Changed WCP header')
    index={v:k for k,v in slots.items() if v}
    expected={f'T{i}_r{r}' for i in range(10) for r in range(1,4)}
    require(set(index)==expected and len(slots)==30,'Changed plex labels')
    return [(index[f'T0_r{r}'],index[f'T2_r{r}']) for r in range(1,4)]


def wcp(workbook):
    with ZipFile(workbook) as book:
        root=ET.fromstring(book.read('xl/workbook.xml'))
        sheet,=[s for s in root.findall('.//{*}sheet') if s.get('name')=='WCP']
        rels=ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))
        member,=[x.get('Target') for x in rels if x.get('Id')==sheet.get(RID)]
        vocabulary=strings(book)
        def labels(row):
            return {cell.get('r').rstrip('0123456789'):vocabulary[int(cell.findtext('{*}v'))]
                    for cell in row.findall('{*}c') if cell.get('t')=='s'}
        with book.open('xl/'+member) as stream:
            rows=(element for _,element in ET.iterparse(stream) if element.tag.split('}')[-1]=='row')
            pairs=slot_pairs(labels(next(rows)),labels(next(rows)))
            for row in rows:
                gene=single(labels(row).get('A',''))
                if gene:
                    values={cell.get('r').rstrip('0123456789'):float(cell.findtext('{*}v'))
                            for cell in row.findall('{*}c') if cell.get('t','n')=='n'
                            and cell.findtext('{*}v') is not None}
                    yield gene,[values.get(t,np.nan)-values.get(c,np.nan) for c,t in pairs]
                row.clear()


def raw(rows):
    for row in rows:
        gene=single(row['Gene names'])
        if (not gene or any(row[k]=='+' for k in ('Reverse','Potential contaminant','Only identified by site'))
                or int(row['Peptides'])<2 or int(row['Unique peptides'])<1):
            continue
        reporters=np.array([[float(row[f'Reporter intensity corrected {t} {r}'] or 0)
                             for t in range(10)] for r in 'ABC'])
        positive=np.isfinite(reporters)&(reporters>0.)
        if positive.sum()>=21:
            yield gene,(np.log2(reporters[:,2]/reporters[:,0])
                        if positive[:,[0,2]].all() else np.full(3,np.nan))


def boston(archive,genes,symbols):
    require(sha(archive)==BUNDLE,'Wrong Boston protein bundle')
    with tarfile.open(archive) as source:
        def extract(name,pin):
            from hashlib import sha256
            member,=[m for m in source.getmembers() if m.isfile() and Path(m.name).name==name]
            content=source.extractfile(member).read()
            require(sha256(content).hexdigest()==pin,'Changed Boston member')
            return BytesIO(content)
        author=align(genes,symbols,wcp(extract('WCP-companion.xlsx',WCP)),width=3)
        with TextIOWrapper(extract('proteinGroups_XX.txt',MAXQUANT)) as table:
            measured=align(genes,symbols,raw(csv.DictReader(table,delimiter='\t')),width=3)
    centered=measured-np.nanmedian(measured,axis=0)
    return dict(log2fc=author.mean(1,keepdims=True),replicates=author,
                raw=measured.mean(1,keepdims=True),raw_replicates=measured,
                centered=centered.mean(1,keepdims=True),centered_replicates=centered)


def seal(analyses,study,site,forecast,pin):
    require_freeze(forecast,pin)
    require(sha(ROOT/'docs/systems_tgfb_reference_plan.md')==PLAN,'Protocol changed')
    genes,symbols,_=axis(analyses)
    if site=='Boston':
        path=analyses.parent/'backups/2026-11-26-mcf10a/recovery/Boston-Paul-MCF10A-whole-cell-proteome.tar.gz'
        values=boston(path,genes,symbols)
        design=dict(assay='whole-cell TMT',contrasts='T2 minus T0 within r1, r2 and r3',
                    raw='Reporter intensity corrected 2 versus 0 in A, B and C',
                    imputation='Author primary includes LLS. Raw ratios require all six reporters.')
    elif site=='EMBL':
        path=study/'private/EMBL_EV1.xlsx'
        require(sha(path)==EV1,'Workbook mismatch')
        values=dict(log2fc=align(genes,symbols,embl(path,'protein'))[:,None])
        design=dict(assay='whole-cell TMT',contrasts='author proteomics limma TGF minus ctrl at 24 h',
                    imputation='Authors apply VSN and KNN before batch removal. No individual plex coefficients.')
    else:
        raise ValueError('Unregistered program')
    require_freeze(forecast,pin)
    folder=study/'score_only'
    folder.mkdir(exist_ok=True,mode=0o700)
    packet=dict(genes=genes,minutes=np.array([1440]),valid=np.isfinite(values['log2fc']),**values)
    target=folder/(site+'.npz')
    with target.open('xb') as f:
        np.savez_compressed(f,**packet)
    with np.load(target,allow_pickle=False) as stored:
        for k,v in packet.items():
            np.testing.assert_array_equal(stored[k],v)
    write_json(folder/(site+'.json'),dict(study=652,site=site,design=design,forecast=pin,
               source=sha(path),files={target.name:sha(target)},plan=PLAN,
               extractor=sha(Path(__file__)),common=sha(ROOT/'scripts/systems_tgfb_reference.py')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analyses',type=Path)
    parser.add_argument('study',type=Path)
    parser.add_argument('site',choices=['Boston','EMBL'])
    parser.add_argument('forecast',type=Path)
    parser.add_argument('pin')
    seal(**vars(parser.parse_args()))
