"""Count advertised records and overlaps only. Absence of a title tag is inconclusive."""
from collections import defaultdict, Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import openpyxl

PANEL = ['CD3','CD25','CD27','CD127','CD279','CD4','CD8','CD14','CD19','CD56','CD45RA']
TAG = re.compile(r'ADT\b|CITE|AbSeq|TotalSeq|surface antibody|feature barcod|antibody.derived',re.I)
FILES = {
    'copenhagen_s2.xlsx':'https://ndownloader.figshare.com/files/58510667',
    'ucsd_abseq_catalog.xlsx':'https://links.lww.com/CTG/A921',
    'GSE239449_TotalSeqC_Annotated.xlsx':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE239nnn/GSE239449/suppl/GSE239449_TotalSeqC_Annotated.xlsx',
    'GSE347367_feature_README.txt':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE347nnn/GSE347367/suppl/GSE347367_feature_README.txt'
}


def conjugates(rows):
    return [s.split("anti-human ")[-1].split(" ")[0] for s in rows if str(s).startswith("TotalSeq")]


def present(labels):
    names = {str(s).split(' ')[0].removesuffix('_TotalSeqC') for s in labels}
    if 'CD8a' in names:
        names.add('CD8')
    return [k for k in PANEL if k in names]


def overlap(series):
    index = defaultdict(set)
    for k,row in series.items():
        for sample in row['samples']:
            index[sample['accession']].add(k)
    shared = {k:Counter() for k in series}
    for group in index.values():
        for k in group:
            shared[k].update(group-{k})
    return {k:dict(sorted(v.items())) for k,v in shared.items()}


def first_blood(titles):
    pattern = r'L-CTCL Patient (\d+), (?:first timepoint, )?PBMCs ex vivo'
    return sorted({m[1] for t in titles if (m:=re.fullmatch(pattern,t))})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panels(folder):
    records = {}
    for filename,url in FILES.items():
        path = folder/filename
        if filename.endswith('xlsx'):
            sheet = openpyxl.load_workbook(path,read_only=True).active
            column = 5 if filename.startswith('GSE') else 0
            labels = [r[column] for r in list(sheet.values)[1:]]
            if filename=='copenhagen_s2.xlsx':
                labels = conjugates(labels)
        else:
            labels = [r.split('\t')[1] for r in path.read_text().splitlines()[1:] if r.startswith('ADT')]
        covered = present(labels)
        tokens = [str(s).split(' ')[0].removesuffix('_TotalSeqC') for s in labels]
        records[filename] = dict(url=url,sha256=sha(path),rows=len(labels),covered=covered,
                                 cd275='CD275' in tokens, repeated=[t for t in PANEL if tokens.count(t)>1],
                                 unresolved=[k for k in PANEL if k not in covered])
    return records


def run(folder,root):
    summaries = sorted(folder.glob('geo_[0-9]*.json'))
    prior = set((folder/'prior_ids.txt').read_text().upper().splitlines())
    selected = set(json.loads((folder/'shortlist.json').read_text()))
    sources = {}
    for path in summaries:
        db = json.loads(path.read_text())['result']
        for k in db['uids']:
            row = db[k]
            assert row['accession'] not in sources
            sources[row['accession']] = row
    shared = overlap(sources)
    assert len(sources)==375 and len(selected)==39
    files = [*summaries,folder/'prior_ids.txt',folder/'shortlist.json']
    for k in sorted(selected):
        catalog = folder/f'{k}_catalog.txt'
        assert catalog.read_text().startswith('^SERIES = '+k)
        files.append(catalog)
    entries = []
    for k,row in sorted(sources.items()):
        ts = [t['title'] for t in row['samples']]
        entries.append(dict(series=k,prior_reference=k in prior,shortlist=k in selected,
            geo_n_samples=row['n_samples'],listed_samples=len(ts),protein_title_hits=sum(bool(TAG.search(t)) for t in ts),
            pbmc_title_hits=sum('pbmc' in t.lower() for t in ts),
            shared_GSM='|'.join(f'{j}={n}' for j,n in shared[k].items()),
            project=row['bioproject'],pubmed='|'.join(str(i) for i in row['pubmedids']),
            link='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+k))
    with (root/'index.csv').open('x') as out:
        writer = csv.DictWriter(out,fieldnames=entries[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(entries)
    retrieval = json.loads((root/'retrieval.json').read_text())
    details = {}
    for k,entry in retrieval.items():
        if entry['status']=='unresolved':
            continue
        path = root/'catalog'/f'{k}.txt'
        assert sha(path)==entry['sha256']
        records = path.read_text().split('^SAMPLE = ')[1:]
        names = [re.search(r'!Sample_title = (.*)',r)[1] for r in records]
        details[k] = dict(institutions=sorted(set(re.findall(r'!Sample_contact_institute = (.*)',path.read_text()))),
                          samples=len(records),shared=shared.get(k),prior_reference=k in prior)
        if k=='GSE226039':
            codes = re.findall(r'GSM\d+_((?:H|CD)\d+)_PBMC_matrix.mtx.gz',path.read_text())
            details[k].update(pbmc_matrix_codes=sorted(set(codes)),pbmc_titles=sum('PBMC' in t for t in names))
        if k=='GSE284075':
            details[k].update(ex_vivo=sum('PBMCs ex vivo' in t for t in names),first=first_blood(names))
        if k=='GSE308745':
            mixes = [t for t in records if 'Feature Barcoding(ADT)' in t.splitlines()[1]]
            antibody_counts = Counter(len(re.findall('TotalSeq-C',re.search('adt: (.*)',t)[1])) for t in mixes)
            details[k].update(adt_pretreatment=len(set(t.splitlines()[1].split(',')[0] for t in mixes
                                                       if 'before treatment' in t.splitlines()[1])),
                              panel_sizes=dict(antibody_counts))
        if k=='GSE347367':
            panels_seen = [r for r in records if ' = adt: ' in r]
            details[k].update(adt=len(panels_seen),id0=sum('ID0' in t for t in panels_seen))
        if k=='GSE239452':
            details[k]['adt_titles'] = sum('(ADT)' in t for t in names)
        if k=='GSE225063':
            details[k]['baseline_cite'] = sum('Baseline' in t and 'CITEseq' in t for t in names)
        if k=='GSE273170':
            details[k]['baseline_adt'] = sum('PBMCs, ADT, Baseline' in t for t in names)
        if k=='GSE274588':
            details[k]['preop_adt'] = sum('pre-tumor resection' in t and 'antibody' in t for t in names)
    summary = dict(assay_files_opened=0,studies=len(sources),prior_ref=len(set(sources)&prior),
                   shortlist=len(selected),prior_shortlist=len(prior&selected),shared_gsm_series=sum(map(bool,shared.values())),
                   sources={p.name:sha(p) for p in files},panel=PANEL,reagents=panels(root/'reagents'),
                   sample_catalogs=retrieval,series=details)
    with (root/'summary.json').open('x') as out:
        json.dump(summary,out,indent=2,sort_keys=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
