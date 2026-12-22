"""Test the nine dual-site ERK spectra against nonphosphorylated peptides from their own runs."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree as ET

import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_reddy_erk_activation import binary_values, channel_series, sorted_reporters


def protein_center(rows):
    require(bool(rows), 'Missing reference proteins')
    proteins = []
    for peptides in rows.values():
        require(bool(peptides) and all(peptides.values()), 'Incomplete reference peptide')
        proteins.append(np.median([np.median(values,axis=0) for values in peptides.values()], axis=0))
    return np.median(proteins, axis=0).tolist()


def scan_panel(path):
    entries, assignments = defaultdict(set), defaultdict(set)
    with gzip.open(path,'rt') as stream:
        table = csv.reader(stream,delimiter='\t')
        columns = next(r for r in table if r and r[0]=='PSH')
        for row in table:
            if not row or row[0] != 'PSM':
                continue
            values = dict(zip(columns,row))
            sequence, protein = values['sequence'],values['accession']
            if values['opt_global_cv_MS:1002217_decoy_peptide'] != '0':
                continue
            assignments[sequence].add(protein)
            mods = {m.split('-')[-1] for m in values['modifications'].split(',')}
            if mods <= {'MOD:01720','MOD:00397','MOD:00425'} and 'MOD:01720' in mods and protein.endswith('_HUMAN') and protein not in ('MK01_HUMAN','MK03_HUMAN'):
                entries[int(values['spectra_ref'].split('=')[-1])].add((protein,sequence))
    return {n: next(iter(ids)) for n,ids in entries.items() if len(ids)==1 and len(assignments[next(iter(ids))[1]])==1}


def review(directory):
    first = RESULTS/'reddy_erk_held_response.json.gz'
    primary = read_json(first)
    originals = json.loads((directory/'native-xml-receipts.json').read_bytes())
    tab_receipts = json.loads((directory/'mztab-recovery.json').read_bytes())
    outputs, grouped = {}, defaultdict(list)
    for name, record in primary['registered_spectrum_runs'].items():
        path = directory/'eligible-xml'/name
        table = directory/'submitted-mztab'/name.replace('.xml.gz','.pride.mztab.gz')
        require(sha(path)==originals[name]['sha256'] and sha(table)==tab_receipts[table.name]['sha256'], 'Changed assay files')
        assignments = scan_panel(table)
        physical = defaultdict(lambda: defaultdict(list))
        with gzip.open(path) as stream:
            for _,element in ET.iterparse(stream):
                if element.tag=='PeptideItem':
                    break
                if element.tag!='spectrum':
                    continue
                scan=int(element.get('id'))
                if scan in assignments:
                    masses=binary_values(element.find('./mzArrayBinary/data'))
                    intensity=binary_values(element.find('./intenArrayBinary/data'))
                    ions=np.array(channel_series(sorted_reporters(masses,intensity)))
                    if ions.min()>0:
                        protein,peptide=assignments[scan]
                        physical[protein][peptide].append(np.log2(ions/ions[0]).tolist())
                element.clear()
        center = protein_center(physical)
        measured = np.asarray(record['median_log2_response'])-center
        omit = [np.asarray(record['median_log2_response'])-protein_center({k:v for k,v in physical.items() if k!=excluded})
                for excluded in physical] if len(physical)>1 else []
        outputs[name]=dict(proteins=len(physical), peptides=sum(map(len,physical.values())),
            spectra=sum(len(s) for p in physical.values() for s in p.values()), center_log2=center,
            centered_ERK_log2=measured.tolist(), omissions_60s_log2_range=[float(min(v[6] for v in omit)),float(max(v[6] for v in omit))] if omit else None)
        grouped[float(name[1:name.index('R')].replace('point','.'))].append(measured)
    model = read_json(RESULTS/'mapk_acute_clock_tight.json.gz')['profiles']
    scores = {}
    for dose, rows in grouped.items():
        y = np.mean(rows,axis=0)
        errors = {}
        for variant, assays in model.items():
            curve = np.array(assays['Reddy'][str(dose)]['ppERK'])
            errors[variant]=mean(abs(y[1:]-np.log2(curve[1:]/curve[0])))
        scores[str(dose)] = dict(replicates=len(rows),normalized_log2=y.tolist(),errors=errors)
    return dict(runs=outputs, doses=scores, source_sha256={p.name:sha(p) for p in
                (first,directory/'native-xml-receipts.json',directory/'mztab-recovery.json',Path(__file__))})


if __name__=='__main__':
    command=argparse.ArgumentParser(description=__doc__)
    command.add_argument('directory',type=Path)
    args=command.parse_args()
    save(RESULTS/'reddy_erk_loading_sensitivity.json.gz',review(args.directory))
