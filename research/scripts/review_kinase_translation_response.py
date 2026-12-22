"""Compare kinase and CDK perturbations with sealed forecasts, per-chain costs and conservation."""
from pathlib import Path

import numpy as np

from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_lincs_prespecified_responses import MYC,PALBO
import simulate_ieg_translation_metabolism as finite


def matched_error(run,arm,minutes,sealed):
    table=run['arms'][arm]['rna_log2_vs_vehicle']
    indices=[run['minutes'].index(t) for t in minutes]
    return max(abs(table[g][i]-v) for g,row in sealed.items() for i,v in zip(indices,row,strict=True))


def review():
    comparisons={}
    sources=[MYC,PALBO]
    ledger,_=finite.load_reference_ledger()
    refs={g:ledger['references'][g][finite.REFERENCE_IDS[g][0]] for g in finite.GENES}
    refs.update(finite.extra_chain_references())
    for drug in ('mek','palbo'):
        paths=[RESULTS/f'MCF10A_kinase_{drug}_nine_{grade}.json.gz' for grade in ('standard','tight')]
        sources+=paths;a,b=map(read_json,paths);grade_error={'rna_log2':0.,'stock_M':0.,'meter_relative':0.}
        require(a['sbml_sha256']==b['sbml_sha256'] and b['units']==['M']*28+['mol']*9,'Different modeled species, currency or units')
        outputs={}
        n=b['state_names'].index('NTP')
        for arm,series in b['arms'].items():
            previous=a['arms'][arm];states=np.asarray(series['metabolic_states']);coarse=np.asarray(previous['metabolic_states'])
            np.testing.assert_allclose(states[0,:28],b['prepared_states'][:28],rtol=1e-14,atol=0.)
            require(np.all(states[0,28:]==0) and np.all(states>=0),'Negative stocks or incorrectly restarted meters')
            grade_error['stock_M']=max(grade_error['stock_M'],float(np.max(abs(states[:,:28]-coarse[:,:28]))))
            grade_error['meter_relative']=max(grade_error['meter_relative'],float(np.max(abs(states[1:,28:]/coarse[1:,28:]-1))))
            for g,curve in series['rna_log2_vs_vehicle'].items():
                grade_error['rna_log2']=max(grade_error['rna_log2'],float(np.max(abs(np.asarray(curve)-previous['rna_log2_vs_vehicle'][g]))))
            for i,(g,ref) in enumerate(refs.items(),28):
                require(b['state_names'][i]==g+'_meter','Incorrect product ordering')
                for c,coefficient in ref['per_chain'].items():
                    np.testing.assert_allclose(series['chain_cost_mol'][g][c],states[:,i]*coefficient,rtol=2e-14,atol=0.)
            if drug=='mek':
                trial=read_json(MYC)['variants']['full']['lincs']
                times=[t for t in trial['minutes'] if t in b['minutes']]
                known=trial['log2_vs_control'][arm]
                d=matched_error(b,arm,times,{'MYC':[known['m_MYC'][trial['minutes'].index(t)] for t in times]})
                protein=[series['protein_fold_vs_vehicle']['MYC'][b['minutes'].index(t)] for t in times]
                np.testing.assert_allclose(np.log2(protein),[known['MYC_protein'][trial['minutes'].index(t)] for t in times],atol=1e-6)
            else:
                p=RESULTS/'palbociclib_dose_shrunk_tight.json.gz'
                if p not in sources:sources.append(p)
                locked=read_json(p)
                dose=next(key for key,v in b['level_to_input'].items() if v==float(arm))
                d=matched_error(b,arm,locked['minutes'],locked['live_log2'][dose])
            outputs[arm]=dict(NTP_mM=states[-1,n]*1000,ATP_mM=states[-1,b['state_names'].index('ATP')]*1000,
                              MYC_fold=series['protein_fold_vs_vehicle']['MYC'][-1],max_registered_RNA_difference=d)
        diagnoses=[v['audit'] for r in (a,b) for v in r['arms'].values()]+[r['prepared_audit'] for r in (a,b)]
        quad=max(max(d['max_meter_relative_error'].values()) for d in diagnoses)
        drift=max(max(x['max_abs_drift_M'] for x in d['conservation'].values()) for d in diagnoses)
        require(grade_error['stock_M']<1e-7 and grade_error['meter_relative']<1e-5 and grade_error['rna_log2']<1e-5 and
                max(v['max_registered_RNA_difference'] for v in outputs.values())<1e-6 and quad<5e-5 and drift<1e-9,'Kinase funding replay diverged')
        comparisons[drug]=dict(precision=grade_error,quadrature_max_relative=quad,max_conserved_drift_M=drift,
                               before_inhibitor_NTP_mM=b['prepared_states'][n]*1000,arms=outputs)
    return dict(comparisons=comparisons,source_sha256={p.name:sha(p) for p in sources},scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'MCF10A_kinase_nine_translation_review.json',review())
