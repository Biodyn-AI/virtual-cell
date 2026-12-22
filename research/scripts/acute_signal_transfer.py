"""Forecast acute growth-factor phospho-ERK and phospho-AKT in a held-out breast cell line."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import warnings

import numpy as np

NORMAL = {'184B5', 'MCF 10A', 'MCF 10F', 'MCF-12A'}
MARKERS = ('pAkt', 'pErk')
TIMES = (10, 30, 90)
FILES = ('hms20137.xls', 'hms20138.xls', 'hms20140.xls', 'niepel_s1.xlsx', 'niepel_s2.xlsx')


def log_fold(signal, baseline):
    if not all(isinstance(x, (float, int)) and math.isfinite(x) and x > 0 for x in (signal, baseline)):
        return None
    return math.log2(signal / baseline)


def ridge(x, y, target):
    """Fit an intercept and standardized ridge slopes using only the donor rows."""
    x = np.array(x, dtype=float)
    target = np.array(target, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        center = np.nanmedian(x, axis=0)
    center = np.nan_to_num(center)
    x = np.where(np.isfinite(x), x, center)
    target = np.where(np.isfinite(target), target, center)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.
    x = (x - center) / scale
    y = np.array(y)
    coefficients = np.linalg.solve(x.T @ x + 4 * np.eye(x.shape[1]), x.T @ (y - y.mean()))
    return float(y.mean() + (target - center) / scale @ coefficients)


def features(cell, marker, controls, basal, subtypes, fields, active):
    marker_basal = math.log2(controls[cell][marker])
    indicators = [float(subtypes[cell] == s) for s in ('normal', 'TNBC', 'HER2amp', 'HR+')]
    values = [basal[cell].get(key) for key in fields]
    # Zero or missing absolute receptor abundance lacks a defined log scale.
    abundances = [math.log2(v) if isinstance(v, (int, float)) and v > 0 else None for v in values]
    return [marker_basal, *indicators, *abundances, *active]


def forecasts(recipient, condition, observations, controls, basal, subtypes, receptors, omit_normal=False):
    ligand, dose, clock, marker = condition
    donors = [d for d, rows in observations.items() if d != recipient and condition in rows
              and (not omit_normal or d not in NORMAL)]
    if len(donors) < 4:
        raise ValueError(f'Insufficient donors for {condition}')
    egf = ('EGF', dose, clock, marker)
    all_fields = sorted({k for d in donors for k in basal[d]})
    family_fields = [*receptors, 'Akt' if marker == 'pAkt' else 'ERK']
    tiers = {}
    for tier in ('de_novo', 'with_EGF'):
        conditioned = tier == 'with_EGF'
        if conditioned and (ligand == 'EGF' or egf not in observations.get(recipient, {})):
            continue
        lines = [d for d in donors if not conditioned or egf in observations[d]]
        y = [observations[d][condition] for d in lines]
        similar = [observations[d][condition] for d in lines if subtypes[d] == subtypes[recipient]]
        scores = {'no_change': 0., 'donor_median': median(y), 'subtype_median': median(similar or y)}
        for label, fields in (('basal_ridge', []), ('receptor_ridge', family_fields), ('all_basal_ridge', all_fields)):
            def row(d):
                active = [observations[d][egf]] if conditioned else []
                return features(d, marker, controls, basal, subtypes, fields, active)
            scores[label] = ridge([row(d) for d in lines], y, row(recipient))
        scores['blend'] = (scores['receptor_ridge'] + scores['all_basal_ridge']) / 2
        if conditioned:
            scores['EGF_transfer'] = observations[recipient][egf]
            scores['EGF_adjusted'] = scores['EGF_transfer'] + median(
                observations[d][condition] - observations[d][egf] for d in lines)
        tiers[tier] = scores
    return tiers


def read_inputs(source, holdout=None):
    import xlrd
    from openpyxl import load_workbook

    def sheet(name):
        return xlrd.open_workbook(source / name).sheet_by_name('Data')

    cell_sheet = load_workbook(source / 'niepel_s1.xlsx', read_only=True, data_only=True)['Cell lines']
    def key(s):
        return s.upper().replace('MDA-MB-', 'MDA-').replace('175VII','175').replace('134VI','134').replace('-', '').replace(' ', '')
    subtype_map = {key(r[0]): r[1] for r in cell_sheet.values if isinstance(r[0], str) and r[1] in ('TNBC', 'HER2amp', 'HR+')}
    receptor_sheet = load_workbook(source / 'niepel_s2.xlsx', read_only=True, data_only=True)['Table S2']
    aliases = {'EGFR': 'ErbB1', 'c-kit': 'c-Kit'}
    receptor_map = {r[1]: [aliases.get(v, v) for v in r[2:6] if v] for r in receptor_sheet.values
                    if r[1] and r[1] != 'Abbreviation'}
    s = sheet('hms20137.xls')
    header = s.row_values(0)
    bi = header.index('Cell Line')
    basal = {r[bi]: {name.split(' (')[0]: v for name, v in zip(header[7:51], r[7:51])} for r in
             (s.row_values(i) for i in range(1, s.nrows))}
    subtypes = {d: 'normal' if d in NORMAL else subtype_map[key(d)] for d in basal}
    if not all(set(receptors).issubset(next(iter(basal.values()))) for receptors in receptor_map.values()):
        raise ValueError('Unknown receptor in canonical source map')
    datasets = {}
    for assay, filename in (('ELISA', 'hms20140.xls'), ('microscopy', 'hms20138.xls')):
        s = sheet(filename)
        header = s.row_values(0)
        ci = header.index('Cell Line')
        control_values, measurements = defaultdict(list), defaultdict(list)
        for i in range(1,s.nrows):
            r = s.row_values(i)
            cell, dose = r[ci], r[7]
            ligand = r[19] if assay == 'ELISA' else r[16]
            if not ligand and dose == 0:
                if assay == 'ELISA':
                    for m,v in zip(MARKERS,r[15:17]):
                        if isinstance(v,(int,float)) and v>0: control_values[cell,m].append(v)
                elif r[11] in MARKERS and isinstance(r[12],(int,float)) and r[12]>0:
                    control_values[cell,r[11]].append(r[12])
            # In freeze mode permit only the receiving EGF reference for the conditional tier.
            elif dose in (1, 100) and (cell != holdout or ligand == 'EGF'):
                if assay == 'ELISA':
                    for m,start in zip(MARKERS,(9,12)):
                        for t,v in zip(TIMES,r[start:start+3]):
                            if isinstance(v,(int,float)) and v>0: measurements[cell,(ligand,int(dose),t,m)].append(v)
                elif r[11] in MARKERS and r[9] in TIMES and isinstance(r[12],(int,float)) and r[12]>0:
                    measurements[cell,(ligand,int(dose),int(r[9]),r[11])].append(r[12])
        controls, measured = defaultdict(dict), defaultdict(dict)
        for (cell,m), values in control_values.items(): controls[cell][m] = mean(values)
        for (cell,cond), values in measurements.items():
            baseline = controls[cell].get(cond[-1])
            ratio = log_fold(mean(values),baseline)
            if ratio is not None: measured[cell][cond] = ratio
        datasets[assay] = measured, controls
    return basal, subtypes, receptor_map, datasets


def run(source, holdout=None):
    basal, subtypes, receptors, datasets = read_inputs(source, holdout)
    report = {}
    for assay,(observed, controls) in datasets.items():
        rows = []
        for cell in ([holdout] if holdout else sorted(observed)):
            for ligand in sorted(receptors):
                for dose in (1,100):
                    for time in TIMES:
                        for marker in MARKERS:
                            cond=ligand,dose,time,marker
                            if marker not in controls[cell] or (not holdout and cond not in observed[cell]):
                                continue
                            for split in (('leave_cell','omit_normal') if cell in NORMAL else ('leave_cell',)):
                                pred=forecasts(cell,cond,observed,controls,basal,subtypes,receptors[ligand],split=='omit_normal')
                                row = {'cell':cell, 'condition':cond, 'split':split, 'predictions':pred}
                                if not holdout: row['observed']=observed[cell][cond]
                                rows.append(row)
        report[assay]=rows
    return report


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--freeze-mcf10a',action='store_true')
    args=cli.parse_args()
    report={'assays':run(args.sources,'MCF 10A' if args.freeze_mcf10a else None),
            'source_sha256':{f:hashlib.sha256((args.sources/f).read_bytes()).hexdigest() for f in FILES}}
    with args.output.open('wb') as stream:
        with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as archive:
            archive.write(json.dumps(report,sort_keys=True,allow_nan=False,separators=(',',':')).encode())
