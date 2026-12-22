"""Reconcile the integrated dose simulator with presealed RNA landmarks, stoichiometry and numerical tolerances."""
from pathlib import Path

import numpy as np

from score_flat90_transfer import RESULTS,read_json,require,save,sha
from simulate_mcf10a_gefitinib import FREEZE
import simulate_ieg_translation_metabolism as finite


def compare_landmarks(run,freeze):
    discrepancies=[]
    for hour,conditions in freeze['forecasts'].items():
        i=run['minutes'].index(float(hour)*60)
        for dose,r in conditions.items():
            estimates=run['dose_response'][str(float(dose))]['rna_log2_vs_vehicle']
            discrepancies.extend(abs(estimates[g][i]-y['dose_mixture']) for g,y in r['log2_vs_untreated'].items())
    return len(discrepancies),max(discrepancies)


def audit():
    paths=[RESULTS/('MCF10A_gefitinib_nine_chain_'+g+'.json.gz') for g in ('standard','tight')]
    standard,tight=map(read_json,paths)
    names=tight['state_names'];n=names.index('NTP')
    require(len(names)==37 and standard['state_names']==names and tight['units']==['M']*28+['mol']*9,'Unexpected funded states')
    ledger,_=finite.load_reference_ledger()
    references={g:ledger['references'][g][finite.REFERENCE_IDS[g][0]] for g in finite.GENES}
    references.update(finite.extra_chain_references())
    errors={'RNA_abs_log2':0.,'stock_abs_M':0.,'meter_relative':0.}
    final={}
    for dose,curves in tight['dose_response'].items():
        previous=standard['dose_response'][dose]
        stocks=np.array(curves['metabolic_states'])
        coarse=np.array(previous['metabolic_states'])
        np.testing.assert_allclose(stocks[0,:28],tight['prepared_states'][:28],rtol=1e-14,atol=0.)
        require(np.all(stocks[0,28:]==0.) and np.all(stocks>=0.),'Invalid restarted funded quantities')
        for i,g in enumerate(references,28):
            require(names[i]==g+'_meter','Chain order differs')
            for key,v in references[g]['per_chain'].items():
                np.testing.assert_allclose(curves['chain_cost_mol'][g][key],stocks[:,i]*v,rtol=2e-14,atol=0.)
        errors['stock_abs_M']=max(errors['stock_abs_M'],float(np.abs(stocks[:,:28]-coarse[:,:28]).max()))
        errors['meter_relative']=max(errors['meter_relative'],float(np.abs(stocks[1:,28:]/coarse[1:,28:]-1).max()))
        for g,arr in curves['rna_log2_vs_vehicle'].items():
            errors['RNA_abs_log2']=max(errors['RNA_abs_log2'],float(np.abs(np.subtract(previous['rna_log2_vs_vehicle'][g],arr)).max()))
        final[dose]=dict(NTP_mM=float(stocks[-1,n]*1000),ATP_mM=float(stocks[-1,names.index('ATP')]*1000),
                         MYC_protein_fold=curves['protein_fold_vs_vehicle']['MYC'][-1])
    num,difference=compare_landmarks(tight,read_json(FREEZE))
    require(num==360 and difference<1e-6 and errors['stock_abs_M']<1e-7 and errors['meter_relative']<1e-5
            and errors['RNA_abs_log2']<1e-6,'Integrated drug response changed or failed precision')
    quadrature=max(max(v['max_meter_relative_error'].values()) for v in tight['diagnostics'].values())
    drift=max(max(t['max_abs_drift_M'] for t in v['conservation'].values()) for v in tight['diagnostics'].values())
    return dict(matched_landmark_dose_times=num,max_landmark_abs_log2_error=difference,max_precision_errors=errors,
                nine_chain_quadrature_max_relative_error=quadrature,max_pool_conservation_drift_M=drift,
                pre_inhibitor_NTP_mM=tight['prepared_states'][n]*1000,final=final,
                source_sha256={p.name:sha(p) for p in [*paths,FREEZE]},scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'MCF10A_gefitinib_nine_chain_review.json',audit())
