"""Certify the retrospective MAE achievable by globally averaging existing protein predictors."""
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def sharp_bound(predictions, target, names):
    n, k = predictions.shape
    if len(target)!=n or len(names)!=k or not np.isfinite(predictions).all() or not np.isfinite(target).all():
        raise ValueError('Require a finite, common held observation panel')
    matrix = sparse.csr_matrix(predictions)
    eye = sparse.eye(n, format='csr')
    inequalities = sparse.bmat([[matrix, -eye], [-matrix, -eye]], format='csr')
    equal = sparse.csr_matrix(np.r_[np.ones(k), np.zeros(n)][None, :])
    solution = linprog(np.r_[np.zeros(k), np.full(n, 1/n)], A_ub=inequalities, b_ub=np.r_[target,-target],
                       A_eq=equal, b_eq=[1.], bounds=(0.,None), method='highs',
                       options={'primal_feasibility_tolerance':1e-9, 'dual_feasibility_tolerance':1e-9})
    if not solution.success:
        raise ValueError(solution.message)
    # Any simplex weight vector gives an upper bound. Any |v_i| <= 1/n gives a dual lower bound.
    weights = np.maximum(0., solution.x[:k]); weights /= weights.sum()
    dual = np.clip(-solution.ineqlin.marginals[:n] + solution.ineqlin.marginals[n:], -1/n, 1/n)
    upper = np.abs(predictions @ weights - target).mean()
    lower = float((dual @ predictions).min() - dual @ target)
    if upper-lower < -1e-10 or upper-lower > 2e-7:
        raise ValueError('The retrospective weighted error lacks a sharp dual certificate')
    envelope = np.clip(target, predictions.min(1), predictions.max(1))
    return dict(observed=n, candidates=k, global_upper_bound=float(upper), global_lower_bound=lower,
                primal_dual_gap=float(max(0.,upper-lower)), row_specific_oracle=float(np.abs(envelope-target).mean()),
                weights={k:float(w) for k,w in zip(names,weights,strict=True) if w>1e-9})


def review(root, earlier, archive, output, adapter):
    from repeat_p21_barr_issue import remote
    from repeat_turnover_external_data import digest
    from repeat_turnover_multichemistry_score import COMPONENTS, physical_target
    from repeat_turnover_sparse_source import save_json

    output.mkdir(exist_ok=True,parents=True); code=Path(__file__).read_text()
    published=json.loads((root/'scores.json').read_text()); reports={}
    for site in ('colorado','padova','colorado_diff'):
        truth=root/(site+'_truth.npz'); source=archive/(site+'_forecast.npz'); original=root/'models'/(site+'_issued.npz')
        if digest(truth)!=published['sites'][site]['truth_sha256'] or digest(source)!=json.loads(source.with_suffix('.json').read_text())['output']:
            raise ValueError('Unexpected historical outcome or archive prediction')
        with (np.load(truth) as t,np.load(earlier/(site+'_packet.npz')) as e,np.load(source) as a,np.load(original) as f):
            np.testing.assert_equal(e['ids'],a['ids']);np.testing.assert_equal(e['ids'],f['ids'])
            ix=dict(zip(t['ids'],range(len(t['ids'])),strict=True)); obs=t['late'][[ix[g] for g in e['ids']]]
            truth_values=physical_target(obs,np.arange(obs.shape[1])); keep=np.isfinite(truth_values)
            historical_names=[f'classical/native/source_{j+1}/calibrated' for j in range(a['full_sources'].shape[1])]
            fields={'three_components':(e['prediction'],list(COMPONENTS)),
                    'ten_components':(np.column_stack([e['prediction'],a['full_sources']]),[*COMPONENTS,*historical_names]),
                    'original_266':(f['values'],f['names'].tolist())}
            site_report={}
            for label,(pred,names) in fields.items():
                part=output/(site+'_'+label+'.json')
                if part.exists():
                    line=json.loads(part.read_text())
                    if line['physical']!=digest(truth) or line['source']!=digest(Path(__file__)):raise ValueError('Stale oracle source')
                else:
                    packet=io.BytesIO();np.savez_compressed(packet,predictions=pred[keep],target=truth_values[keep],names=names)
                    line=dict(physical=digest(truth),original=digest(original),source=digest(Path(__file__)),
                              bound=json.loads(remote(adapter,code,packet.getvalue())))
                    save_json(part,line)
                site_report[label]=line['bound']
        reports[site]=site_report
    save_json(output/'bounds.json',dict(sites=reports,original_scores=digest(root/'scores.json'),diagnostic_uses_outcomes=True))


if __name__=='__main__':
    if len(sys.argv)==1:
        with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
            print(json.dumps(sharp_bound(b['predictions'],b['target'],b['names'].tolist()),allow_nan=False))
    else:
        review(*(Path(p) for p in sys.argv[1:6]))
