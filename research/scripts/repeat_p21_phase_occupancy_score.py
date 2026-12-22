"""Preserve original and phase-calibrated rankings independently on the identical held rows."""
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_external_score import evaluate
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

NOMINEE='phase_blend_rpe_intact'
PAIRS={key:(NOMINEE,ref) for key,ref in [('uniform_phase','phase_blend_uniform_intact'),
       ('original_mapping','phase_legacy_blend_intact'),('clearance','phase_blend_rpe_clearance_disabled'),
       ('p53','phase_blend_rpe_p53_disabled'),('direct_blend','phase_direct_blend'),('original_nominee','convex_intact')]}
PAIRS.update(phase_weights_native=('phase_raw_rpe_intact','phase_raw_uniform_intact'),
             clearance_native=('phase_raw_rpe_intact','phase_raw_rpe_clearance_disabled'),
             p53_native=('phase_raw_rpe_intact','phase_raw_rpe_p53_disabled'))


def score(folder):
    main=folder.parent/'p21_external_transfer_88'
    parent=json.loads((main/'held_results.json').read_text())
    own=json.loads((folder/'issue_restore.json').read_text())
    if own['registration']!=digest(folder/'registration.md'):raise ValueError('Different frozen phase experiment')
    rows={}
    for site in ('harvard','zurich'):
        frozen=main/(site+'_frozen.npz')
        base=json.loads((main/'issue_manifest.json').read_text())
        if digest(frozen)!=base['files'][frozen.name]:raise ValueError('Different earlier frozen predictions')
        extra=folder/(site+'_model.npz');source=json.loads(extra.with_suffix('.json').read_text())
        if digest(extra)!=source['output'] or digest(extra)!=own['projections'][site]:raise ValueError('Different phase predictions')
        with np.load(frozen) as a,np.load(extra) as b:
            np.testing.assert_equal(a['ids'],b['ids']);target=folder/frozen.name
            names=np.r_[a['names'],b['names']]
            if len(set(names))!=78:raise ValueError('Incomplete expanded roster')
            save_npz(target,dict(ids=a['ids'],names=names,fields=a['fields'],values=np.column_stack([a['values'],b['values']])))
        endpoint=main/(site+'_outcomes.npz')
        if digest(endpoint)!=parent['groups'][site]['endpoint']:raise ValueError('Changed original readout')
        rows[site],_=evaluate(folder,site,endpoint,NOMINEE,PAIRS)
        for method,old in parent['groups'][site]['methods'].items():
            for metric in ('spearman','percentile_mae','concordance'):
                np.testing.assert_allclose(rows[site]['methods'][method][metric],old[metric],atol=1e-12)
    save_json(folder/'held_results.json',dict(earlier_issue=digest(main/'issue_manifest.json'),earlier_results=digest(main/'held_results.json'),
             registration=digest(folder/'registration.md'),nominee=NOMINEE,groups=rows,primary_unchanged=True))


if __name__=='__main__':score(Path(sys.argv[1]))
