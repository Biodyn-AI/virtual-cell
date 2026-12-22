"""Reconstruct original glioblastoma BAGEL matrices and score frozen methods."""
import argparse
import itertools
import json
from pathlib import Path
import re
import numpy as np
from openpyxl import load_workbook
from fresh_organoid_glioma_acquire import require_frozen,STUDY
from fresh_organoid_glioma_score import compare_screens,load_forecasts,score_panel
from organoid_trplet import digest

# Coordinates are original 1-based header row and Python half-open column offsets.
SCREENS={
    'macleod_focused':('assay_macleod_s4.xlsx','GBM5K_qBF',2,0,1,24),
    'macleod_mixed':('assay_macleod_s4.xlsx','GBM5K+TKO_qBF',2,0,1,30),
    'macleod_s6':('assay_macleod_s6.xlsx','Sheet1',2,0,1,28),
    'richards_normalized':('assay_richards_s9.xlsx','Sheet1',1,0,1,12),
    'richards_raw':('assay_richards_s8.xlsx','Sheet1',1,1,2,13),
}


def parse_rows(header,rows,gene_col,first,stop,excluded):
    donors=[]
    for raw in header[first:stop]:
        text=str(raw).strip();match=re.fullmatch(r'((?:G|BT)[0-9]+R?)(?:_L)?',text)
        if not match:raise ValueError(f'Unrecognized GSC culture column {text}')
        donors.append(match.group(1))
    if len(set(donors))!=len(donors):raise ValueError('Duplicate donor columns')
    genes=[];scores=[];negative_controls={str(g).casefold() for g in excluded}
    for row in rows:
        gene=row[gene_col]
        if gene is None or str(gene).strip().casefold() in negative_controls:continue
        genes.append(str(gene).strip())
        scores.append([-float(v) if v is not None and str(v).strip() not in ('NA','NaN','') else np.nan for v in row[first:stop]])
    if len(genes)!=len(set(genes)):raise ValueError('The assay must have one row per target')
    return np.array(donors),np.array(genes),np.asarray(scores).T


def prepare(root):
    study=root/'analyses'/STUDY;source=root/'source-archives'/STUDY;require_frozen(study)
    records=json.loads((source/'assay_originals.json').read_text())
    for item in records['files']:
        if digest(source/item['name'])!=item['sha256']:raise ValueError('Archived workbook changed')
    book=load_workbook(source/'assay_macleod_s3.xlsx',read_only=True,data_only=True)
    library={str(g):code for g,code in book.worksheets[0].iter_rows(min_row=3,max_col=2,values_only=True) if g}
    book.close();excluded={gene for gene,code in library.items() if code=='NT'}
    if excluded!={'LacZ','EGFP','Luciferase','AAVS1'}:raise ValueError('Unexpected negative-control guides')
    metadata={}
    for key,(name,sheet,header,gene_col,first,stop) in SCREENS.items():
        w=load_workbook(source/name,read_only=True,data_only=True);s=w[sheet]
        rows=iter(s.iter_rows(min_row=header,max_col=stop,values_only=True));fields=next(rows)
        donors,genes,y=parse_rows(fields,rows,gene_col,first,stop,excluded);w.close()
        p=study/f'actual_{key}.npz';np.savez_compressed(p,donors=donors,genes=genes,fitness=y)
        metadata[key]=dict(file=name,sheet=sheet,donors=donors.tolist(),genes=len(genes),finite=int(np.isfinite(y).sum()),matrix_sha256=digest(p),source_sha256=digest(source/name),
                           source_library_missing=sorted(set(library)-set(genes)-excluded) if key=='macleod_focused' else None,
                           assay_targets_outside_source_library=sorted(set(genes)-set(library)) if key=='macleod_focused' else None)
    (study/'actual_sources.json').write_text(json.dumps(metadata,indent=2)+'\n')


def read_actual(study,key):
    p=study/f'actual_{key}.npz';meta=json.loads((study/'actual_sources.json').read_text())
    if meta[key]['matrix_sha256']!=digest(p):raise ValueError('Stored screen matrix changed')
    with np.load(p) as b:return b['donors'],b['genes'],b['fitness']


def run(root,key):
    study=root/'analyses'/STUDY;screen=read_actual(study,key);ids,methods=load_forecasts(study)
    panels={}
    for profile in ['neoplastic','all','culture']:
        for label,keep in [('all_models',True),('expanded',False)]:
            panels[profile+'_'+label]=score_panel(screen,profile,methods,ids,keep)
    shared={x.split('_',1)[1] for x in ids if x.startswith('neoplastic_')}&{x.split('_',1)[1] for x in ids if x.startswith('culture_')}&set(screen[0])
    if len(shared)>=1:
        for profile in ['neoplastic','culture']:
            for label,keep in [('all_models',True),('expanded',False)]:
                panels['matched_input_'+profile+'_'+label]=score_panel(screen,profile,methods,ids,keep,shared)
    record=dict(source=key,global_seal_sha256=digest(study/'global_seal.json'),panels=panels)
    (study/f'scores_{key}.json').write_text(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n')


def compare(root):
    study=root/'analyses'/STUDY;out={}
    for left,right in itertools.combinations(SCREENS,2):
        out[left+'__'+right]=compare_screens(read_actual(study,left),read_actual(study,right))
    (study/'screen_agreement.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','compare',*SCREENS]);p.add_argument('root',type=Path);args=p.parse_args()
    if args.stage=='prepare':prepare(args.root)
    elif args.stage=='compare':compare(args.root)
    else:run(args.root,args.stage)
