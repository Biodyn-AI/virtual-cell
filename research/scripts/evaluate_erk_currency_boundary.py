#!/usr/bin/env python3
"""Read-only global chemical boundary from accepted ERK phosphate counters."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.phosphate_chemistry import CURRENCY_COMPOSITION, phosphorylation_currency_ledger


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True); args = parser.parse_args()
    run = ROOT/'runs/erk_phosphate_v1'
    names = {
        'summary':run/'summary.json',
        'audit':ROOT/'results/erk_energy_boundary_audit_v1.json',
        'saved_review':ROOT/'results/erk_phosphate_saved_review_v1.json',
        'chemistry_review':ROOT/'results/erk_currency_convention_source_review_v1.json',
    }
    # These accepted receipts precede this bookkeeping evaluation; no source
    # trajectory, kinetic fit, mass assignment or reference dataset is revised.
    expected = {
        'summary':'9aa950f6e51ea1feb05197cca932c988349d8a9df4b6bbcf190d6a04a002cf10',
        'audit':'cc5fb85ad9ddb46c06c35161d9778ca953d98a6889799654e7033fa6e26315c4',
        'saved_review':'63d44251206d358a4c62ca4635db2e21f92ada89ecd876074c684b5efcb0a9b7',
        'chemistry_review':'167c35f849b65073f07aee2b063c44ca804866cbaf154d04106d0db55d8542b0',
    }
    snapshots = {}
    for name,path in names.items():
        if digest(path) != expected[name]: raise ValueError('Accepted receipt changed: '+name)
        snapshots[str(path)] = expected[name]
    summary,audit,chemistry = [json.loads(names[key].read_text()) for key in ['summary','audit','chemistry_review']]
    if summary.get('passed') is not True or chemistry.get('passed') is not True:
        raise ValueError('Passing source and chemical-convention receipts required')
    native = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
    if summary['protocol']['input_sha256'][native] != 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c':
        raise ValueError('ATP/site interpretation requires the exact source with dormant vP75')
    for name,checksum in summary['protocol']['input_sha256'].items():
        if digest(ROOT/name) != checksum: raise ValueError('Inherited source changed: '+name)
        snapshots[str(ROOT/name)] = checksum
    for path in [Path(__file__),ROOT/'src/vhcell/phosphate_chemistry.py',ROOT/'tests/test_phosphate_chemistry.py']:
        snapshots[str(path)] = digest(path)
    reference_names = {'ATP':'ATP','ADP':'ADP','water':'H2O','Pi_release_equivalent':'Pi','proton':'H+'}
    xml_formula = '{http://www.sbml.org/sbml/level3/version1/fbc/version2}chemicalFormula'
    xml_charge = '{http://www.sbml.org/sbml/level3/version1/fbc/version2}charge'
    metadata = {row['name']:row for row in audit['native_Human2_cytoplasmic_currencies']}
    for name,reference in reference_names.items():
        row = metadata[reference]
        atoms = {element:int(number or '1') for element,number in re.findall(r'([A-Z][a-z]?)(\d*)',row[xml_formula])}
        atoms['charge'] = int(row[xml_charge])
        if any(atoms.get(element,0) != CURRENCY_COMPOSITION[name].get(element,0)
               for element in set(atoms)|set(CURRENCY_COMPOSITION[name])):
            raise ValueError('Native chemical convention differs: '+name)
    checks = {}; prefix_count = 0
    for condition in summary['protocol']['conditions']:
        name = condition['name']; path = run/(name+'.npz')
        if digest(path) != summary['artifact_sha256'][path.name]: raise ValueError('Retained trace changed')
        if summary['conditions'][name]['dormant_vP75_literal_zero'] is not True:
            raise ValueError('A dormant non-elementary addition was activated')
        snapshots[str(path)] = digest(path)
        with np.load(path,allow_pickle=False) as archive:
            stock,amounts = archive['phosphate_inventory_mol'],archive['cumulative_phosphate_mol']
            if (stock.shape != (241,) or amounts.shape != (241,3)
                    or not np.array_equal(archive['times'],np.linspace(0,86400,241))):
                raise ValueError('Complete registered stock/counter/time arrays required')
            if archive['counters'].tolist() != ['ERK_phosphate_addition',
                    'ERK_dephosphorylation_release_equivalent','ERK_phosphoprotein_loss']:
                raise ValueError('Counter identities differ')
            reports = [phosphorylation_currency_ledger(float(stock[0]),float(value),
                        *map(float,events)) for value,events in zip(stock,amounts)]
        prefix_count += len(reports)
        checks[name] = {'checked_prefixes':len(reports),'final_global_boundary':reports[-1],
            'maximum_absolute_element_or_charge_residual_mol':max(abs(value) for report in reports
                for value in report['element_and_charge_residual_mol'].values()),
            'maximum_absolute_inventory_error_mol':max(abs(report['inventory_error_mol']) for report in reports)}
    if any(digest(path) != checksum for path,checksum in snapshots.items()): raise ValueError('An input changed')
    receipt = {'created_utc':datetime.now(timezone.utc).isoformat(),'passed':True,
        'source_and_code_sha256':snapshots,'checked_trace_prefixes':prefix_count,'conditions':checks,
        'primary_chemistry_sources':['https://www.rhea-db.org/rhea/46608','https://www.rhea-db.org/rhea/10684'],
        'new_integrations':0,'new_optimizations':0,'metabolic_tasks_added':0,'pool_state_writers_added':0,
        'experimental_validation':False,'compartment_assignment':None,
        'scope':'Global modification-dependent currency boundary only; no full protein formula, free-Pi pool, FBA feasibility or ATP-dependent kinetics.'}
    with args.output.open('x') as handle:handle.write(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'prefixes':prefix_count,'output':str(args.output)}))


if __name__ == '__main__': main()
