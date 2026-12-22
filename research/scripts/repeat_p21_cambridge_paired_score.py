"""Score same-cell optical sensitivity after the primary and supplemental releases are restored."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

from repeat_p21_cambridge_score import block_mean, draw_scores, NOMINEE
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def correlations(y, predictions):
    centered_truth = rankdata(y) - (len(y)+1)/2
    centered_forecasts = rankdata(predictions, axis=0) - (len(y)+1)/2
    scale = np.linalg.norm(centered_forecasts,axis=0) * np.linalg.norm(centered_truth)
    return np.divide(centered_truth @ centered_forecasts, scale, out=np.zeros_like(scale), where=scale>0)


def score(folder, backup):
    primary = folder.parent / 'p21_cambridge_external_93'
    packets = [(folder, 'p21_cambridge_optics_paired_issue_recovery.json', 'cambridge_conventional.npz'),
               (primary, 'p21_cambridge93_results_recovery.json', 'cambridge_outcomes.npz')]
    for directory, receipt, name in packets:
        signed = Path(json.loads((backup/receipt).read_text())['snapshot']) / 'data/study' / name
        if digest(signed) != digest(directory/name):
            raise ValueError('Different held or prediction values')
    with np.load(folder/'cambridge_conventional.npz') as revised, np.load(primary/'cambridge_frozen.npz') as original, np.load(primary/'cambridge_outcomes.npz') as endpoint:
        np.testing.assert_equal(revised['ids'],endpoint['ids'])
        np.testing.assert_equal(original['ids'],revised['ids'])
        names=revised['names'].tolist()
        indices=[original['names'].tolist().index(m) for m in names]
        old=original['values'][:,indices]
        new=revised['values']
        fields=original['fields']
        np.testing.assert_equal(endpoint['fields'],fields)
        truth=endpoint['values'][:,0]
    with np.load(primary/'cambridge_field_metrics.npz') as direct:
        keys=direct['full_fields'].tolist()
        archived=direct['full'][:,0][:,indices]
    combined=[]
    for field in keys:
        include=fields==field
        predictions=np.column_stack([old[include],new[include]])
        combined.append(correlations(truth[include],predictions))
    split=len(names)
    metrics=np.asarray(combined)
    np.testing.assert_allclose(metrics[:,:split],archived,atol=1e-12)
    out=folder/'paired_fields.npz'
    save_npz(out,dict(names=np.asarray(names),fields=np.asarray(keys),original=metrics[:,:split],revised=metrics[:,split:]))
    rng=np.random.default_rng(93102)
    nominee=names.index(NOMINEE)
    rivals=np.setdiff1d(np.arange(split),[nominee])
    tables={}
    for line in ('both','HMEC','MCF7'):
        rows=[i for i,k in enumerate(keys) if line=='both' or k.split('/')[0]==line]
        groups=[tuple(keys[i].split('/')) for i in rows]
        field_scores=metrics[rows]
        point=block_mean(groups,field_scores)
        draws=np.vstack([draw_scores(groups,field_scores,rng,32) for _ in range(128)])
        diff=draws[:,split:]-draws[:,:split]
        gains=draws[:,split+nominee]-draws[:,split+rivals].max(axis=1)
        strongest=int(rivals[np.argmax(point[split+rivals])])
        methods={}
        for i,k in enumerate(names):
            methods[k]=dict(original=float(point[i]),revised=float(point[split+i]),change=float(point[split+i]-point[i]),
                 paired_change_95=np.quantile(diff[:,i],[.025,.975]).tolist(),revised_95=np.quantile(draws[:,split+i],[.025,.975]).tolist(),
                 revised_rank=int(1+np.sum(point[split:]>point[split+i])))
        tables[line]=dict(methods=methods,fields=len(rows),strongest=names[strongest],
                gain=float(point[split+nominee]-point[split+strongest]),reselected_gain_95=np.quantile(gains,[.025,.975]).tolist())
    save_json(folder/'paired_held.json',dict(nominee=NOMINEE,methods=split,results=tables,fields=digest(out),
              original_verification=float(np.max(abs(metrics[:,:split]-archived))),receiving_rows=len(truth)))


if __name__ == '__main__':
    score(Path(sys.argv[1]),Path(sys.argv[2]))
