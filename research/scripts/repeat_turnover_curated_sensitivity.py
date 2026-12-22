"""Transfer corrected gene and isoform annotations on the already-disclosed historical panels."""
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

from repeat_turnover_arrested104_inputs import call
from repeat_turnover_arrested_historical_public import POST,SITES,SOURCE
from repeat_turnover_development_intervals import review
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import physical_target
from repeat_turnover_source_stack import convex_weights
from repeat_turnover_sparse_source import save_json,save_npz


def issue(analyses):
    root=analyses/SOURCE;post=analyses/POST;audit=post/'protein_accession_audit';base=post/'protein_arrested_rate_development'
    stage=audit/'sensitivity';stage.mkdir(parents=True,exist_ok=True)
    declared=json.loads((audit/'report.json').read_text())
    source=audit/'human_rates_curated.npz';adapter=post/'transport/remote_capacity.py'
    if digest(source)!=declared['rate_sha256']:raise ValueError('Corrected physical source differs')
    here=Path(__file__).parent;priors='import numpy as np\nfrom scipy.optimize import minimize\n'+inspect.getsource(convex_weights)
    code="import sys,types\nm=types.ModuleType('repeat_turnover_source_stack')\nsys.modules[m.__name__]=m\nexec("+repr(priors)+",m.__dict__)\n"+(here/'repeat_turnover_arrested_rate.py').read_text()
    with np.load(source) as s:
        rates=dict(zip(s['ids'],s['rate'],strict=True));full=set(s['ids'][s['all_accessions_resolved']])
        isoforms=set(s['ids'][s['all_suffixes_curated']])
    scopes={'supported':set(rates),'complete':full,'isoforms':isoforms}
    previous=[post/p for p in ('protein_conditional_development','protein_source_stack_development','protein_shared_frontier',
                                 'protein_disjoint_donor','protein_arrested_rate_development')]
    earlier=json.loads((root/'scores.json').read_text())
    reports={}
    for site in SITES:
        names=[];predictions=[];metadata={}
        path=base/(site+'_packet.npz')
        if digest(path)!=json.loads((base/(site+'_forecast.json')).read_text())['packet']:raise ValueError('Historical receiver differs')
        with np.load(path) as b:
            inp={k:b[k] for k in b.files};ids=b['ids'];train=b['train_ids']
        for rule,allowed in scopes.items():
            folder=stage/rule;folder.mkdir(exist_ok=True)
            for dest,axis in [('train_rates',train),('query_rates',ids)]:
                inp[dest]=np.array([rates[g] if g in allowed else np.nan for g in axis])
            inp['strict']=np.isin(ids,list(full));p=folder/(site+'_packet.npz');save_npz(p,inp)
            output=call(folder,site,p,code,adapter)
            with np.load(output) as b:
                values=b['values'];np.testing.assert_equal(b['ids'],ids)
                fallback=~np.isfinite(inp['query_rates'])
                np.testing.assert_equal(values[fallback],np.repeat(inp['fallback'][fallback,None],len(b['names']),axis=1))
                names.extend('curated/'+rule+'/'+n for n in b['names']);predictions.append(values)
                metadata[rule]=dict(training=int(b['covered_train']),held=int(b['covered_query']),external_weight=float(b['weights'][-1]),
                                    packet=digest(p),forecast=digest(output))
        outputs=stage/(site+'_forecast.npz');save_npz(outputs,dict(names=np.array(names),values=np.column_stack(predictions),ids=ids))
        for p in [root/'models'/(site+'_issued.npz'),*[s/(site+'_forecast.npz') for s in previous]]:
            with np.load(p) as b:
                np.testing.assert_equal(b['ids'],ids);names.extend(b['names'].tolist());predictions.append(b['values'])
        if len(set(names))!=len(names):raise ValueError('Duplicate historical error column')
        truth=root/(site+'_truth.npz')
        if digest(truth)!=earlier['sites'][site]['truth_sha256']:raise ValueError('Historical receiver measurement changed')
        with np.load(truth) as b:
            ix=dict(zip(b['ids'],range(len(b['ids'])),strict=True));obs=b['late'][[ix[g] for g in ids]]
            target=physical_target(obs,np.arange(obs.shape[1]))
        matrix=np.column_stack(predictions);maes={}
        for rule,allowed in [('all',set(ids)),*scopes.items()]:
            keep=np.isfinite(target)&np.isin(ids,list(allowed))
            maes[rule]=dict(observed=int(keep.sum()),mae=dict(zip(names,np.abs(matrix[keep]-target[keep,None]).mean(0).tolist(),strict=True)))
        reports[site]=dict(scopes=maes,model=metadata,bank=digest(outputs),truth=digest(truth))
    save_json(stage/'comparison.json',dict(sites=reports,source=digest(source),historical=True))
    # All alternatives enter the competing field in every bootstrap replicate.
    for rule in scopes:
        substitute=stage/rule/'paired';substitute.mkdir(exist_ok=True)
        for site in SITES:
            file=substitute/(site+'_forecast.npz')
            if not file.exists():
                os.link(stage/(site+'_forecast.npz'),file)
            if digest(file)!=reports[site]['bank']:raise ValueError('Changed comparison bank')
        nominee='curated/'+rule+'/arrested_rate_stack'
        if not (substitute/'uncertainty.json').is_file():
            review(root,substitute,adapter,nominee,['arrested_rate_stack','curated/'+rule+'/arrested_rate_matched_ablation'],previous)


if __name__=='__main__':issue(Path(sys.argv[1]).resolve())
