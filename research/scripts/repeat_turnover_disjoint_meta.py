"""Transfer protein model weights after excluding every receiving gene from donor weight fitting."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import COMPONENTS, physical_target, verify_release
from repeat_turnover_sparse_source import save_json, save_npz
from repeat_turnover_shared_frontier_review import GROUPS


def select_donor(donor_ids, donor_targets, all_receiver_ids):
    if len(set(donor_ids)) != len(donor_ids) or len(set(all_receiver_ids)) != len(all_receiver_ids):
        raise ValueError('Duplicate primary gene identifiers')
    return np.isfinite(donor_targets) & ~np.isin(donor_ids, all_receiver_ids)


def review(root, shared, stage, adapter):
    verify_release(root)
    declared=json.loads((root/'scores.json').read_text())
    matrix={}; targets={}; banks={}; old_sources={}
    for site in ('colorado','padova','colorado_diff'):
        bank=root/'models'/(site+'_issued.npz'); physical=root/(site+'_truth.npz')
        if digest(physical)!=declared['sites'][site]['truth_sha256']:
            raise ValueError('Different historical target')
        with np.load(bank) as b,np.load(physical) as t:
            ids=b['ids']; names=b['names'].tolist()
            ix=dict(zip(t['ids'],range(len(t['ids'])),strict=True))
            observed=t['late'][[ix[g] for g in ids]]
            target=physical_target(observed,np.arange(observed.shape[1]))
            matrices={}
            sources=['classical/native/source_'+str(i)+'/calibrated' for i in range(1,8)]
            for label,field in zip(GROUPS,[list(COMPONENTS),list(COMPONENTS)+sources,sorted(names)],strict=True):
                matrices[label]=(field,b['values'][:,[names.index(c) for c in field]])
        matrix[site]=matrices;targets[site]=target;banks[site]=ids
        old_sources[site]=dict(physical=digest(physical),bank=digest(bank))
    stage.mkdir(exist_ok=True,parents=True)
    solver=Path(__file__).with_name('repeat_turnover_oracle_geometry.py')
    code=solver.read_text().split("if __name__=='__main__':")[0]+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as packet:
    report={}
    for label in packet['groups'].tolist():
        report[label]=sharp_bound(packet[label],packet['target'],packet[label+'_names'].tolist())
    print(json.dumps(report,allow_nan=False))
"""
    results={}
    prior_folders=[shared.parent/'protein_conditional_development',shared.parent/'protein_source_stack_development',shared]
    for receiver, donor in [('colorado','padova'),('padova','colorado'),('colorado_diff','padova')]:
        receiver_ids=banks[receiver]; donor_ids=banks[donor]
        selected=select_donor(donor_ids,targets[donor],receiver_ids)
        stamp=stage/(receiver+'_donor.json')
        design=stage/(receiver+'_donor.npz')
        if not stamp.exists():
            groups={'target':targets[donor][selected], 'groups':np.array(GROUPS),'donor_ids':donor_ids[selected]}
            for label in GROUPS:
                names,values=matrix[donor][label]
                groups[label]=values[selected];groups[label+'_names']=np.array(names)
            save_npz(design,groups)
            estimates=json.loads(remote(adapter,code,design.read_bytes()))
            save_json(stamp,dict(donor=donor,receiver=receiver,inputs=old_sources,packet=digest(design),
                                 source=digest(solver),fits=estimates,receiving_outcomes_in_fit=0))
        proof=json.loads(stamp.read_text())
        if proof['inputs']!=old_sources or proof['packet']!=digest(design) or proof['source']!=digest(solver):
            raise ValueError('Unbound physical source, weight fit or donor mask')
        with np.load(design) as b:
            np.testing.assert_equal(b['donor_ids'],donor_ids[selected])
            if np.intersect1d(b['donor_ids'],receiver_ids).size:
                raise ValueError('Donor weights were fitted on a receiving gene')
        predicted={}
        for label in GROUPS:
            names,values=matrix[receiver][label]
            weight=np.array([proof['fits'][label]['weights'].get(n,0.) for n in names])
            np.testing.assert_allclose(weight.sum(),1.,rtol=0.,atol=1e-8)
            predicted['disjoint_donor_'+label]=values@weight
        output=stage/(receiver+'_forecast.npz')
        save_npz(output,dict(ids=receiver_ids,names=np.array(list(predicted)),values=np.column_stack(list(predicted.values()))))
        save_json(output.with_suffix('.json'),dict(donor=digest(stamp),output=digest(output),receiver=old_sources[receiver]))
        names,forecasts=matrix[receiver]['original_266']
        names=names.copy(); arrays=[forecasts]
        for folder in [*prior_folders,stage]:
            with np.load(folder/(receiver+'_forecast.npz')) as b:
                np.testing.assert_equal(b['ids'],receiver_ids);names.extend(b['names'].tolist());arrays.append(b['values'])
        if len(set(names))!=len(names):
            raise ValueError('Duplicate comparison')
        combined=np.column_stack(arrays);measured=np.isfinite(targets[receiver])
        common=np.isin(receiver_ids,donor_ids[np.isfinite(targets[donor])])
        by_scope={}
        for label,keep in [('original',measured),('shared_measured',measured & common),('receiver_only_measured',measured & ~common)]:
            errors=np.abs(combined[keep]-targets[receiver][keep,None]).mean(0)
            mae=dict(zip(names,errors.tolist(),strict=True))
            by_scope[label]=dict(cases=int(keep.sum()),mae=mae,strongest=names[int(errors.argmin())],
                                 ranks={m:1+int(np.sum(errors<mae[m]-1e-12)) for m in predicted})
        results[receiver]=dict(donor=donor, donor_training=int(selected.sum()), donor_observed=int(np.isfinite(targets[donor]).sum()),
                               receiver_issued=len(receiver_ids),fields=by_scope,procedure='Weights exclude all receiver-issued genes')
    save_json(stage/'comparison.json',dict(sites=results,source=digest(Path(__file__)),exploratory=True))


if __name__=='__main__':
    review(*(Path(p) for p in sys.argv[1:5]))
