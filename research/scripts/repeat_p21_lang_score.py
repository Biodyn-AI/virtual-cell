"""Score true published-model and source-profile comparisons alongside all earlier external p21 methods."""
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_external_score import evaluate
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

def score(folder):
    main=folder.parent/'p21_external_transfer_88';prior=folder.parent/'p21_external_phase_occupancy'
    protection=json.loads((folder/'issue_restore.json').read_text())
    released=json.loads((main/'held_results.json').read_text());phase=json.loads((prior/'held_results.json').read_text())
    pairs={k+'_'+v:('native_'+k+'_'+v,'empirical_'+k+'_'+v) for k in ('prb','prb_dna') for v in ('raw','residual','blend')}
    for k in ('native','empirical'):
        pairs[k+'_adding_DNA']=(k+'_prb_dna_raw',k+'_prb_raw')
        pairs[k+'_versus_direct_spline']=(k+'_prb_raw','prb_spline')
    rows={}
    for site in ('harvard','zurich'):
        earlier=prior/(site+'_frozen.npz');extra=folder/(site+'_model.npz')
        if digest(extra)!=protection['projections'][site]:raise ValueError('Different native issue')
        with np.load(earlier) as a,np.load(extra) as b:
            np.testing.assert_equal(a['ids'],b['ids']);names=np.r_[a['names'],b['names']]
            if len(set(names))!=90:raise ValueError('Incomplete expanded field')
            save_npz(folder/(site+'_frozen.npz'),dict(ids=a['ids'],fields=a['fields'],names=names,values=np.column_stack([a['values'],b['values']])))
        endpoint=main/(site+'_outcomes.npz')
        if digest(endpoint)!=released['groups'][site]['endpoint']:raise ValueError('Different held observations')
        row,_=evaluate(folder,site,endpoint,'convex_intact',pairs)
        updated,_=evaluate(folder,site,endpoint,'phase_blend_rpe_intact',{})
        row['phase_nominee_comparison']={k:updated[k] for k in ('nominee','rank','spearman','strongest','gain','reselected_95')}
        for name,old in phase['groups'][site]['methods'].items():
            for metric in ('spearman','percentile_mae','concordance'):np.testing.assert_allclose(row['methods'][name][metric],old[metric],atol=1e-12)
        rows[site]=row
    save_json(folder/'held_results.json',dict(main=digest(main/'held_results.json'),phase=digest(prior/'held_results.json'),
             main_nominee='convex_intact',phase_nominee='phase_blend_rpe_intact',groups=rows))


if __name__=='__main__':score(Path(sys.argv[1]))
