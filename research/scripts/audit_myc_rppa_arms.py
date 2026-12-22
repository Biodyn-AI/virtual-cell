"""Split the Gross total-MYC contrast into its two loading-normalized arms."""
import csv
import io
import json
import math
from pathlib import Path
import sys

from golan_lavi_rppa_replicates import download
from score_gross_myc_protein import ANNOTATION
from score_gross_rppa_erk import HOURS, MATRIX_URL, MATRIX_SIZE, MATRIX_SHA256

MARKERS={'c-Myc':('MYC','NA'), 'eIF4E':('EIF4E','NA'), '4E-BP1':('EIF4EBP1','NA'),
         '4E-BP1_pS65':('EIF4EBP1','S65'), 'GSK-3a-b':('GSK3A GSK3B','NA'),
         'GSK-3a-b_pS21_S9':('GSK3A GSK3B','S21 S9')}


def split_arms(row,hours):
    arms={group:[float(row[f'{group}_{h}']) for h in hours] for group in ('PBS','EGF')}
    if not all(math.isfinite(x) for values in arms.values() for x in values):
        raise ValueError('Invalid RPPA value')
    return dict(**arms, log2_contrast=[e-p for e,p in zip(arms['EGF'],arms['PBS'])],
                **{a+'_log2_change_from_1h':[v-vs[0] for v in vs] for a,vs in arms.items()})


def audit():
    annotation=list(csv.DictReader(io.StringIO(download(*ANNOTATION).decode())))
    table=list(csv.DictReader(io.StringIO(download(MATRIX_URL,MATRIX_SIZE,MATRIX_SHA256).decode())))
    rows={}
    for name,identity in MARKERS.items():
        annotated=[r for r in annotation if r['MDD_style'].replace('\\_','_')==name]
        if len(annotated)!=1 or tuple(annotated[0][k] for k in ('Symbols','Sites'))!=identity:
            raise ValueError(f'Unknown antibody identity {name}')
        match,=[r for r in table if r['antibody']==name]
        rows[name]=split_arms(match,HOURS)
    markers={}
    for label,phospho,total in [('4EBP1','4E-BP1_pS65','4E-BP1'),('GSK3','GSK-3a-b_pS21_S9','GSK-3a-b')]:
        markers[label+'_phospho_to_total_ratio_of_contrasts']=[
            2**(a-b) for a,b in zip(rows[phospho]['log2_contrast'],rows[total]['log2_contrast'])]
    return dict(hours=HOURS,matrix_sha256=MATRIX_SHA256,annotation_sha256=ANNOTATION[2],
                antibody_rows=rows,descriptive_markers=markers,
                units='Each arm is the median loading-normalized log2 signal. No absolute per-cell scale.')


if __name__=='__main__':
    report=audit()
    with Path(sys.argv[1]).open('x') as out:
        json.dump(report,out,allow_nan=False,separators=(',',':'))
        out.write('\n')
