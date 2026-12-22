#!/usr/bin/env python3
"""Independent operator/flux replay, without task builders or optimizers."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quality(matrix, bounds, flux):
    residual = np.asarray(matrix@flux).ravel()
    scale = np.maximum(1., np.asarray(abs(matrix)@abs(flux)).ravel())
    metrics = [float(max(abs(residual))), float(max(abs(residual)/scale)),
               float(max(0., max(bounds[:,0]-flux), max(flux-bounds[:,1])))]
    if not np.all(np.isfinite(flux)) or not all(np.isfinite(metrics)) or max(metrics) > 1e-9:
        raise ValueError('Independent full-balance/bounds replay failed')
    return metrics


def verify_endpoints(matrix, bounds, zeros, peaks, tasks, ports, capacities):
    zeros, peaks, capacities = np.asarray(zeros), np.asarray(peaks), np.asarray(capacities)
    count = len(tasks); controls = [*tasks,*ports]
    if (zeros.shape != (count,matrix.shape[1]) or peaks.shape != zeros.shape
            or capacities.shape != (count,) or len(ports) != count
            or len(set(controls)) != 2*count or np.any(capacities <= 0)
            or not np.all(np.isfinite(capacities))):
        raise ValueError('One finite positive pure endpoint per distinct owner required')
    metrics = []
    for index, (zero, peak, capacity) in enumerate(zip(zeros, peaks, capacities)):
        pure_bounds = np.array(bounds, copy=True)
        inactive = [column for other,pair in enumerate(zip(tasks,ports))
                    if other != index for column in pair]
        pure_bounds[inactive] = 0
        metrics.extend([quality(matrix,pure_bounds,zero), quality(matrix,pure_bounds,peak)])
        if (np.any(zero[controls] != 0) or np.any(peak[inactive] != 0)
                or np.any(abs(peak[[tasks[index],ports[index]]]-capacity) > 1e-10*capacity)):
            raise ValueError('Independent endpoint birth/owner check failed')
    return metrics


def verify_request(matrix, bounds, zeros, peaks, tasks, ports, capacities, requested):
    requested, capacities = np.asarray(requested,float), np.asarray(capacities,float)
    if (requested.shape != capacities.shape or not np.all(np.isfinite(requested))
            or np.any(requested < 0) or np.any(capacities <= 0)):
        raise ValueError('One finite nonnegative request per positive-capacity owner required')
    weights = requested/capacities
    if sum(weights) > 1: raise ValueError('Simultaneous request exceeds the inner simplex')
    baseline = zeros[0]
    parts = weights[:,None]*(peaks-baseline)
    flux = baseline+parts.sum(axis=0); metrics = quality(matrix,bounds,flux)
    for columns in [tasks,ports]:
        selected = flux[columns]
        if np.any(selected[requested == 0] != 0) or np.any(abs(selected-requested) > 1e-10*requested):
            raise ValueError('A request has an independent birth offset or mismatched delivery')
    incremental = [float(max(abs(matrix@part)))/rate if rate else 0.
                   for part,rate in zip(parts,requested)]
    if not np.all(np.isfinite(incremental)) or max(incremental) > 1e-6:
        raise ValueError('Incremental resource balance is unresolved at the event scale')
    return {'quality':metrics,'incremental_per_event':incremental,
            'sum_weights':float(sum(weights)),'task_fluxes':flux[tasks].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    summary_path = args.run/'summary.json'; summary = json.loads(summary_path.read_text())
    if summary.get('passed') is not True: raise ValueError('A successful resource run is required')
    plan = summary['protocol']; snapshots = {str(summary_path):digest(summary_path),str(Path(__file__)):digest(__file__)}
    for name,checksum in plan['input_sha256'].items():
        path = root/name
        if digest(path) != checksum: raise ValueError('Registered source changed: '+name)
        snapshots[str(path)] = checksum
    for name,checksum in summary['artifact_sha256'].items():
        if Path(name).name != name: raise ValueError('Simple artifact names required')
        path = args.run/name
        if digest(path) != checksum: raise ValueError('Retained output changed: '+name)
        snapshots[str(path)] = checksum
    import cobra
    from cobra.util.array import create_stoichiometric_matrix
    sys.path.insert(0,str(root/'scripts'))
    spec = importlib.util.spec_from_file_location('review_native_contexts',root/'scripts/run_pten_coupling.py')
    loader = importlib.util.module_from_spec(spec); spec.loader.exec_module(loader)
    def prohibited(*args,**kwargs): raise AssertionError('An optimizer is forbidden during independent replay')
    cobra.Model.optimize = prohibited
    models,_ = loader.load_models(); checks = {}; started = time.monotonic()
    for context,model in models.items():
        audits = [entry['audit'] for entry in summary['contexts'][context]['tasks']]
        if len(audits) != 4 or [audit['event'] for audit in audits] != [event['name'] for event in plan['events']]:
            raise ValueError('Four registered audit owners required')
        # Rebuild directly from retained coefficient records, rather than call
        # either public builder or the production certificate/witness helpers.
        for audit in audits:
            for name in ['MAR13082','MAR10062']: model.reactions.get_by_id(name).bounds = (0,0)
            token = audit.get('chain_metabolite',audit.get('polymer_metabolite'))
            model.add_metabolites([cobra.Metabolite(token,formula=audit['formal_formula'],
                charge=audit['formal_charge'],compartment=audit.get('compartment','c'))])
            coefficients = audit.get('translation_stoichiometry',audit.get('polymerization_stoichiometry'))
            task = cobra.Reaction(audit['translation_reaction'],lower_bound=0,upper_bound=1000)
            task.add_metabolites({model.metabolites.get_by_id(key):value for key,value in coefficients.items()})
            if task.check_mass_balance(): raise ValueError('Retained task chemistry is unbalanced')
            drain = cobra.Reaction(audit['delivery_reaction'],lower_bound=0,upper_bound=1000)
            drain.add_metabolites({model.metabolites.get_by_id(token):-1})
            model.add_reactions([task,drain])
        ids = [reaction.id for reaction in model.reactions]
        matrix = create_stoichiometric_matrix(model,array_type='lil').tocsr()
        bounds = np.array([reaction.bounds for reaction in model.reactions]); zeros=[]; peaks=[]
        tasks = [ids.index(audit['translation_reaction']) for audit in audits]
        ports = [ids.index(audit['delivery_reaction']) for audit in audits]
        capacities = np.array([item['endpoint']['capacity'] for item in summary['contexts'][context]['tasks']])
        for index in range(4):
            name = context+'_endpoint_'+str(index)+'.npz'
            if name not in summary['artifact_sha256']: raise ValueError('Endpoint is not authenticated')
            with np.load(args.run/name,allow_pickle=False) as saved:
                if saved['ids'].tolist() != ids: raise ValueError('Native reaction ordering changed')
                zeros.append(saved['zero']); peaks.append(saved['peak'])
        zeros,peaks = np.asarray(zeros),np.asarray(peaks)
        endpoint_metrics = verify_endpoints(matrix,bounds,zeros,peaks,tasks,ports,capacities)
        requests = [np.array(summary['contexts'][context]['continuous_four_owner_ceiling_request'])]
        for entry in plan['traces']:
            with np.load(root/entry['path'],allow_pickle=False) as saved:
                requests.extend(saved['birth_rate_mol_s']*3.6e6/(plan['dry_mass_pg']*1e-12))
        requests.extend([np.zeros(4),*[requests[0]*np.eye(4)[index] for index in range(4)]])
        reports = [verify_request(matrix,bounds,zeros,peaks,tasks,ports,capacities,request) for request in requests]
        checks[context] = {'zero_peak_metrics':endpoint_metrics,'independent_witnesses':len(reports),
            'maximum_sum_weights':max(report['sum_weights'] for report in reports),
            'maximum_primal_metric':max(max(report['quality']) for report in reports),
            'maximum_incremental_per_event':max(max(report['incremental_per_event']) for report in reports)}
    if any(digest(path) != checksum for path,checksum in snapshots.items()): raise ValueError('Audit input changed')
    report = {'created_utc':datetime.now(timezone.utc).isoformat(),'passed':True,'contexts':checks,
        'input_and_code_sha256':snapshots,'new_integrations':0,'optimizer_calls':0,
        'task_builder_calls':0,'production_witness_helper_calls':0,'wall_seconds':time.monotonic()-started,
        'scope':'Independent numerical feasible-point/ownership replay; no exact optimum or physiological prediction claim.'}
    with args.output.open('x') as handle: handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'output':str(args.output),'contexts':checks}))


if __name__ == '__main__': main()
