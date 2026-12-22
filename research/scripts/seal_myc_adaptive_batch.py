"""Seal native, sustained and delayed MYC forecasts before reading the separate plate batch."""
from score_flat90_transfer import RESULTS,read_json,require,save,sha


if __name__=='__main__':
    standard=RESULTS/'myc_adaptive_ljp005.json.gz';tight=RESULTS/'myc_adaptive_ljp005_tight.json.gz'
    a,b=map(read_json,(standard,tight))
    require(a['sbml_sha256']==b['sbml_sha256'] and a['plates']==b['plates'],'Batch model identities disagree')
    delta=max(abs(v-w) for u,r in a['by_residual'].items() for g,curve in r['rna_log2_vs_vehicle'].items()
              for v,w in zip(curve,b['by_residual'][u]['rna_log2_vs_vehicle'][g]))
    require(delta<1e-5,'RNA tolerances disagree')
    pred=b['by_residual']['0.1']['rna_log2_vs_vehicle']['MYC']
    discrepancy=max(abs(pred[b['minutes'].index(h*60)]-y) for h,y in zip((3,24),b['fit']['conditional_log2']))
    require(discrepancy<.15,'Feedback changed the calibration substantially')
    sources=['lincs_mek_kinase_forecast_tight.json.gz','myc_erk_synthesis_external_seal.json.gz','myc_response_memory_ljp006_fit.json.gz']
    save(RESULTS/'myc_adaptive_ljp005_seal.json.gz',dict(tight_sha256=sha(tight),standard_sha256=sha(standard),sbml_sha256=b['sbml_sha256'],
         max_abs_RNA_solver_difference=delta,conditional_vs_live_training_max_deviation=discrepancy,
         sources={n:sha(RESULTS/n) for n in sources}))
