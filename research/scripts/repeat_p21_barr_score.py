"""Report every original Family 82 method and 13 independent published-model competitors."""
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_paired_radiation_score import PAIRS,DEGRON_PAIRS,NOMINEE,summarize
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json

BARR_PAIRS={'barr_paired_clearance':('barr_both_soft_intact','barr_both_soft_disabled'),
            'barr_input':('barr_both_soft_intact','barr_p21_soft_intact'),
            'barr_blend_clearance':('barr_blend_intact','barr_blend_disabled')}


def score(folder):
    primary=folder.parent/'p21_paired_5gy';reference=json.loads((primary/'held_results.json').read_text());issuance=json.loads((folder/'issued.json').read_text());receipt=json.loads((folder/'issue_restore.json').read_text())
    if receipt['issued']!=digest(folder/'issued.json') or reference['issue']!=digest(primary/'issue_manifest.json'):raise ValueError('Incomplete provenance')
    verified=json.loads((folder/'native_verified.json').read_text())
    if verified['native']!=issuance['native']:raise ValueError('Native verification mismatch')
    rows={}
    for group,source in issuance['groups'].items():
        if digest(folder/(group+'.npz'))!=source['projections'] or digest(primary/(group+'_early.npz'))!=source['earlier'] or digest(primary/(group+'_outcomes.npz'))!=reference['groups'][group]['outcome']:raise ValueError(group)
        with np.load(primary/(group+'_early.npz')) as x,np.load(primary/(group+'_frozen.npz')) as base,np.load(primary/(group+'_degron.npz')) as degron,np.load(folder/(group+'.npz')) as ext,np.load(primary/(group+'_outcomes.npz')) as outcome:
            for d in (base,degron,ext,outcome):np.testing.assert_array_equal(x['ids'],d['ids'])
            weight=np.ptp(np.percentile(x['early'],[10,90],axis=1),axis=0);w=weight[weight>0];floor=max(1e-10,.1*np.median(w)) if len(w) else 1.;sel=outcome['observed']
            names=[n for table in (base,degron,ext) for n in table['names'].tolist()];values=np.column_stack([d['values'] for d in (base,degron,ext)]);raw=abs(values[sel]-outcome['target'][sel,None]);err=raw/np.maximum(weight[sel,None],floor)
            losses=err.mean(axis=0);row=summarize(err,raw,names,{**PAIRS,**DEGRON_PAIRS,**BARR_PAIRS});row['barr_ranks']={n:1+int(np.sum(losses<losses[names.index(n)])) for n in ext['names'].tolist()};row['issued']=len(sel);row['observed']=int(sel.sum());row['between_preparation_95']=None
            assert len(set(names))==143 and np.isclose(reference['groups'][group]['normalized'],row['normalized'])
            for n in names:
                if n in reference['groups'][group]['expanded_130']['methods']:np.testing.assert_allclose(reference['groups'][group]['expanded_130']['methods'][n]['normalized'],row['methods'][n]['normalized'])
            rows[group]=row
    save_json(folder/'held_results.json',dict(methods=143,nominee=NOMINEE,original_issue=reference['issue'],barr_issue=receipt['issued'],barr_source_check=digest(folder/'native_verified.json'),groups=rows))


if __name__=='__main__':score(Path(sys.argv[1]))
