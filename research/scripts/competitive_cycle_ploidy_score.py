"""Measure held genome-doubling effects from the original figures and compare the frozen ratios."""
import argparse
import re
import zlib
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from competitive_cycle_mass import FILE, SHA
from hms48_source import digest
from lineage_clock import load, save


LOCK = '68ebfed1fd36024764e1206d821f4ced1ab8f9d08e432440041c81960551408a'
PDF = 'competitive_cycle_ploidy_preprint.pdf'
PDF_HASH = '0edbc4c7a67ceaf82238959c247575ad7494c00479ca225cf073699723714c89'
EXTENDED = '41586_2022_4578_MOESM21_ESM.xlsx'
EXTENDED_HASH = 'b05708a7bc5177f84df356541bae73c8d3b27a77e3444fdaca3b5962bb837276'


def figure_pixels(pdf):
    # The archived PDF embeds Figure 4 as lossless RGB with a separate opacity mask.
    def stream(number, channels):
        header = pdf.split(f'\n{number} 0 obj\n'.encode(), 1)[1]
        attributes, compressed = header.split(b'stream\r\n', 1)
        length = int(re.search(rb'/Length (\d+)', attributes).group(1))
        if b'/Width 1496' not in attributes or b'/Height 1690' not in attributes:
            raise ValueError('Unexpected original Figure 4 dimensions')
        return np.frombuffer(zlib.decompress(compressed[:length]), np.uint8).reshape((1690,1496,channels))
    rgb, opacity = stream(86,3), stream(87,1).astype(float) / 255.
    return rgb * opacity + 255. * (1. - opacity)


def published_means(raw):
    image = figure_pixels((raw / PDF).read_bytes())
    # The authors print the fold changes over B/D. A visible tetraploid mean-height line
    # gives the corresponding approximate hour scale. Gray squares obscure the RPE diploid bar.
    panels = {}
    for label, ratio, cells, rounds, levels, window, top, bottom in [
        ('independent_hepatocyte', 1.34, [81,50], 4, 50., (223,230), 92.,354.5),
        ('independent_rpe', 1.07, [130,52], 3, 20., (630,637), 512.5,774.)]:
        lo, hi = window
        row = lo + np.argmax(np.sum(image[lo:hi,1255:1300].max(axis=2) < 80., axis=1))
        tetraploid = (bottom-row)*levels/(bottom-top)
        panels[label] = {'ratio':ratio, 'mean_diploid_h':float(tetraploid/ratio),
                         'mean_tetraploid_h':float(tetraploid), 'n_nuclei':cells,
                         'experiments_reported':rounds,'tetraploid_mean_row':int(row),
                         'scale':'published ratio, approximate hours from tetraploid mean bar'}
    return panels


def workbook_effects(raw):
    panels = {}
    for tag, file, tab, start, pairs in [
        ('rpe',FILE,'Figure 3i',3,[(0,1),(2,3)]),
        ('hct116',EXTENDED,'Extended data Fig 8i and j',4,[(0,1),(3,4)])]:
        sheet = load_workbook(raw/file,read_only=True,data_only=True)[tab]
        rows = list(sheet.values)
        for protocol, (d,t) in zip(['MS','EnR'],pairs):
            if (rows[start-2][d], rows[start-2][t]) != ('D','T'):
                raise ValueError('Unexpected source column labels')
            group = []
            sensitivity = []
            annotations = []
            for col in [d,t]:
                values, clean = [], []
                for row_number, row in enumerate(rows[start-1:], start):
                    value = row[col]
                    if value is None:
                        continue
                    if isinstance(value,str):
                        if value != '23*':
                            raise ValueError(f'Unknown annotation {value}')
                        value = 23.
                        annotations.append(row_number)
                    else:
                        clean.append(value)
                    values.append(value)
                group.append(np.array(values))
                sensitivity.append(np.mean(clean))
            diploid, tetraploid = group
            panels[tag+'_'+protocol] = {'ratio':float(tetraploid.mean()/diploid.mean()),
                                        'mean_diploid_h':float(diploid.mean()), 'mean_tetraploid_h':float(tetraploid.mean()),
                                        'n_cells':[len(diploid),len(tetraploid)], 'tagged_rows':annotations,
                                        'ratio_omitting_annotated':float(sensitivity[1]/sensitivity[0])}
    return panels


def score(raw, frozen):
    for name, sha in [(FILE,SHA),(EXTENDED,EXTENDED_HASH),(PDF,PDF_HASH)]:
        if digest(raw/name)!=sha:
            raise ValueError(f'Changed source {name}')
    panels = {**published_means(raw),**workbook_effects(raw)}
    for name, observed in panels.items():
        src = frozen['panels'][name if name in frozen['panels'] else 'same_lab']
        for budget in ('ratios','mass_doubles_sensitivity'):
            observed[budget] = {method:{'forecast_ratio':pred,'ratio_absolute_error':abs(pred-observed['ratio']),
                                       'absolute_error_h':observed['mean_diploid_h']*abs(pred-observed['ratio'])}
                                for method,pred in src[budget].items()}
    return {'forecast_sha256':LOCK,'panels':panels}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('raw','frozen','output'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    if digest(a.frozen)!=LOCK:
        parser.error('Use the registered ploidy forecasts')
    save(a.output,score(a.raw,load(a.frozen)))
