"""Fit receptor-associated class I PI3K catalytic activity to one human-cell lipid contrast."""
import argparse
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from scipy.optimize import brentq

from forecast_class_i_a66 import build_context, forecast, stimulus_excess_ratio
from score_flat90_transfer import RESULTS, read_json, require, save, sha

SOURCE_NAME = 'A66-BYL - Reprocessing over total PI.xlsx'
SOURCE_SHA = '6a897e3b4604df885146ea0ef888addf4815f9693e1548d74ef334b28492325c'
SEAL = RESULTS / 'class_i_a66_blinded_forecast.json'
CONDITIONS = ('D-0','A-0','D-1','A-1')


def workbook_cells(path, sheet_name):
    """Read released cached values, including the experiment-specific molecular species."""
    with ZipFile(path) as book:
        sheets = ET.fromstring(book.read('xl/workbook.xml')).findall('.//{*}sheet')
        sheet, = [s for s in sheets if s.get('name') == sheet_name]
        link = sheet.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        relation, = [r for r in ET.fromstring(book.read('xl/_rels/workbook.xml.rels')) if r.get('Id') == link]
        strings = [''.join(si.itertext()) for si in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        target = relation.get('Target')
        cells = {}
        for cell in ET.fromstring(book.read('xl/'+target)).findall('.//{*}c'):
            value = cell.findtext('{*}v')
            if value is not None:
                cells[cell.get('r')] = strings[int(value)] if cell.get('t') == 's' else float(value)
        return cells


def donor_ratios(runs):
    averages = {a: mean(r[a] for r in runs) for a in CONDITIONS}
    def excess(r):
        return stimulus_excess_ratio(r['D-1'], r['D-0'], r['A-1'], r['A-0'])
    return dict(experiments=runs, means=averages, experiment_ratios=[excess(r) for r in runs],
                ratio_of_excesses=excess(averages), direct_EGF_ratio=averages['A-1']/averages['D-1'])


def read_donor(path):
    require(sha(path)==SOURCE_SHA, 'Different deposited lipid workbook')
    cells = workbook_cells(path, 'PIP3')
    expected = ['Sample','C36:2','C36:1','C38:4','C38:3','C38:2','Total']
    species_sums, reported, detail = [], [], []
    for columns, label in [('ABCDEFG','23rd experiment'), ('IJKLMNO','24th experiment')]:
        require(cells[columns[0]+'1']==label and [cells[c+'3'] for c in columns]==expected,
                'Unexpected condition or lipid layout')
        sums, totals, components = {}, {}, {}
        for group, row in zip(CONDITIONS, ('4','5','7','8')):
            require(cells[columns[0]+row]==group,'Drug/stimulus cell label changed')
            components[group]={s:cells[c+row] for s,c in zip(expected[1:-1], columns[1:-1])}
            sums[group]=sum(components[group].values())
            totals[group]=cells[columns[-1]+row]
        species_sums.append(sums); reported.append(totals); detail.append(components)
    require([cells['A'+str(i)] for i in range(25,29)]==['-A66/-EGF','+A66/-EGF','-A66/+EGF','+A66/+EGF'],
            'Written treatment assignments changed')
    return dict(species_sums=donor_ratios(species_sums), reported_totals=donor_ratios(reported),
                individual_species=detail, lipid_units='ISD- and total PI-normalized percent of total vehicle/mock')


def fit(path):
    lock=read_json(SEAL)
    require(all(sha(RESULTS/n)==h for n,h in lock['forecasts'].items()),'Registered forecasts changed')
    donor=read_donor(path)
    observed=donor['species_sums']['ratio_of_excesses']
    tol=1e-9
    context=build_context(tol)
    def levels(fraction):
        arms=forecast(context,fraction,tol,[0,1])
        return {arm:values['PIP3_total_nmol'][-1] for arm,values in arms.items()}
    base=levels(1.)
    search={}
    def ratio(fraction):
        if fraction not in search:
            points=levels(fraction)
            search[fraction]=stimulus_excess_ratio(base['EGF'],base['mock'],points['EGF'],points['mock'])
        return search[fraction]
    ends=[ratio(0.),ratio(1.)]
    require(ends[1]>ends[0], 'Donor response orientation changed')
    bracketed=ends[0]<=observed<=ends[1]
    fraction=brentq(lambda x:ratio(x)-observed,0.,1.,xtol=2e-9) if bracketed else min((0.,1.),key=lambda x:abs(ratio(x)-observed))
    fitted=ratio(fraction)
    require(not bracketed or abs(fitted-observed)<1e-6,'Lipid fit failed')
    return dict(fraction=fraction,donor=donor,fitted_ratio=fitted,bracketed=bracketed,grid=search,
                workbook_sha256=sha(path),forecast_seal_sha256=sha(SEAL),sbml_sha256=context[-1],script_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('workbook',type=Path)
    args=parser.parse_args()
    save(RESULTS/'class_i_pi3k_a66_lipid_fit.json.gz',fit(args.workbook))
