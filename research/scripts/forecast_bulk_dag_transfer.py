"""Freeze absolute signaling DAG and an independently measured bulk-stock sensitivity."""
import argparse
from hashlib import sha256
from math import isfinite, log2
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from forecast_egf_dag_lipid import DAG, dag_projection, verify_moiety
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

PLAN = ROOT / 'docs/DAG_BULK_STOCK_TRANSFER_PLAN.md'
DONOR_NAME = 'Louie2013-mmc2.xlsx'
DONOR_SHA = '84cf3c94ec8993ec740fdbbde3c8694d2e918980160c33f20aebaec51618b41f'
CHECKPOINT_SHA = '6f6aa66fc9fd05e36607d93288a9f8bafaf9a39a70ac0f8e444b4f68cdd771a3'
SCENARIOS = {16: (40., [0., 1.]), 18: (40., [0., 1.]), 48: (20., [0., 540., 720., 900.])}


def offsets(mean_pmol_per_million, sem):
    require(isfinite(mean_pmol_per_million) and isfinite(sem) and 0 <= sem < mean_pmol_per_million,
            'Invalid donor mean or SEM')
    # One pmol per million cells is one billionth of an nmol per cell.
    return {name: amount * 1e-9 for name, amount in (
        ('bulk_mean', mean_pmol_per_million), ('bulk_minus_sem', mean_pmol_per_million - sem),
        ('bulk_plus_sem', mean_pmol_per_million + sem))}


def log_contrasts(treated, control, background):
    require(len(treated) == len(control) > 0 and isfinite(background) and background >= 0,
            'Invalid common background or unaligned stocks')
    require(all(isfinite(x) and x >= 0 and x + background > 0 for seq in (treated, control) for x in seq),
            'Nonphysical numerator or denominator')
    return [log2((a + background) / (b + background)) for a, b in zip(treated, control)]


def workbook_cells(path, sheet_name):
    # Keep cached Excel errors as text. Several unused derivative cells divide by zero.
    with ZipFile(path) as book:
        sheet, = [s for s in ET.fromstring(book.read('xl/workbook.xml')).findall('.//{*}sheet')
                  if s.get('name') == sheet_name]
        rid = sheet.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        link, = [r.get('Target') for r in ET.fromstring(book.read('xl/_rels/workbook.xml.rels')) if r.get('Id') == rid]
        strings = [''.join(s.itertext()) for s in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        cells = {}
        for c in ET.fromstring(book.read('xl/' + link)).findall('.//{*}c'):
            cached = c.findtext('{*}v')
            if cached is None:
                continue
            kind = c.get('t')
            cells[c.get('r')] = strings[int(cached)] if kind == 's' else cached if kind in ('e', 'str') else float(cached)
    return cells


def donor_evidence(book):
    require(sha(book) == DONOR_SHA, 'Louie source has changed')
    cells = workbook_cells(book, '10A lines d4-lipids')
    require([cells[k] for k in ('B1', 'U2', 'U3', 'A3', 'A6', 'A7', 'A8')] ==
            ['d4-incorporated lipids (pmoles/million cells)', 'C16:0/C18:1 DAG', 'NH4+ adduct',
             '10A C16:0 FFA', '10A d4-C16:0 FFA', 'av', 'sem'], 'Unexpected tracer assay labels')
    return dict(mean_pmol_per_million=cells['U7'], sem_pmol_per_million=cells['U8'],
                isotope_channel_unlabeled_control=cells['U4'], p_value=cells['U9'],
                label='C16:0/C18:1 after d4-palmitate', offsets_nmol_per_cell=offsets(cells['U7'], cells['U8']),
                source_sha256=DONOR_SHA)


def contrasts(arms, reference, bounds):
    forecasts = {}
    for name, pool, amount in [('free', 'free', 0.), ('total', 'total', 0.),
                               *((name, 'total', amount) for name, amount in bounds.items())]:
        numerator = arms['EGF'][pool][1:]
        denominator = (arms['vehicle'][pool][1:] if reference == 'matched_vehicle' else
                       [arms['EGF'][pool][0]] * len(numerator))
        forecasts[name] = log_contrasts(numerator, denominator, amount)
    forecasts['constant'] = [0.] * len(numerator)
    return forecasts


def simulate(hours, book):
    import libsbml
    from fit_erk_rna_response import background
    from fit_hgf_signal_availability import trajectory
    from forecast_met_plc_transfer import kinetic_state
    from vhcell.rna_regulation_profiles import build_research_profile

    donor = donor_evidence(book)
    xml, evidence = build_research_profile(background(), 'flat90-pol2', RESULTS)
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    require(sha256(xml.encode()).hexdigest() == read_json(RESULTS / 'acute_egf_dag_18h_freeze.json.gz')['model_sha256'],
            'Model is different from the original acute DAG forecast')
    edges = verify_moiety(model)
    rhs, start, _ = kinetic_state(xml, hours, 1e-9)
    dose, minutes = SCENARIOS[hours]
    arms = {}
    for label, concentration in [('vehicle', 0.), ('EGF', dose * .156)]:
        states = trajectory(rhs, start, 'E', concentration, minutes, 1e-9)
        pools = {s: states[rhs.species.index(s)] * model.getCompartment(model.getSpecies(s).getCompartment()).getSize()
                 for s in sorted(DAG)}
        measured = dag_projection(pools)
        require(all(np.all(np.isfinite(x)) and min(x) >= 0 for x in measured.values()), 'Nonphysical DAG stock')
        arms[label] = {key: x.tolist() for key, x in measured.items()}
    reference = 'own_0h' if hours == 48 else 'matched_vehicle'
    return dict(withdrawal_h=hours, EGF_ng_ml=dose, minutes=minutes, reference=reference,
                amounts_nmol_per_cell=arms, model_log2=contrasts(arms, reference, donor['offsets_nmol_per_cell']),
                donor=donor, native_edges=edges, model_sha256=sha256(xml.encode()).hexdigest(),
                profile=evidence['profile'], code_sha256=sha(Path(__file__)), plan_sha256=sha(PLAN))


def scenario_path(hours):
    return RESULTS / f'bulk_dag_transfer_{hours}h_forecast.json.gz'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hours', type=int, choices=SCENARIOS)
    parser.add_argument('donor_book', type=Path)
    args = parser.parse_args()
    output = scenario_path(args.hours)
    save(output, simulate(args.hours, args.donor_book))
    print(sha(output))
