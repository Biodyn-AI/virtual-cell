import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_carrera_rna import design_contrasts, load_matrix, losses, median_log_scales, RUNS


def test_genome_wide_even_log_median_and_zero_exclusion():
    panel=np.array([[1.,4.],[4.,4.],[0.,100.]])
    assert np.allclose(median_log_scales(panel),[2**-.5,2**.5])


def test_guide_balance_uses_ratio_of_replicate_means_and_keeps_undefined():
    samples=np.array([[1,3,3,3,8,0,4,4,8,4,4,2],[0,0,1,2,3,4,4,4,1,2,4,8]],dtype=float)
    views=design_contrasts(samples,np.ones(12))
    assert views['NT1'][0,1]==pytest.approx(np.log2(1.5))
    assert views['guide_balanced'][0,1]==pytest.approx((np.log2(1.5)-1)/2)
    assert np.isnan(views['NT1_rep2'][0,2])
    assert np.isnan(views['guide_balanced'][1]).all()
    assert np.array_equal(views['NT2'][1],[0,1,2,3])


def test_losses_weight_each_complete_gene_once_and_count_neutral_signs():
    observed=np.array([[-1.,1.],[-2.,2.],[1.,np.nan]])
    predicted=np.array([[-1.,1.],[0.,1.],[1.,1.]])
    report=losses(observed,predicted)
    assert report['n']==2
    assert report['mae']==pytest.approx(.75)
    assert report['gain_vs_constant']==pytest.approx(.75)
    assert report['won']==2
    assert report['correct_direction_endpoints']==3 and report['neutral_forecast_endpoints']==1
    assert losses(observed[2:],predicted[2:])['mae'] is None


def test_full_tsv_rejects_missing_columns_duplicate_genes_and_negative_values(tmp_path):
    path=tmp_path/'matrix.tsv.gz'
    def write(columns,rows):
        with gzip.open(path,'wt') as file:
            file.write('\t'.join(['ensembl_gene_id',*columns])+'\n'+rows)
    row='ENSG1'+'\t1'*12+'\n'
    write(RUNS,row)
    ids,values=load_matrix(path)
    assert ids==['ENSG1'] and values.shape==(1,12)
    for cols,rows in [(RUNS[:-1],row),(RUNS,row+row),(RUNS,row.replace('\t1','\t-1',1))]:
        write(cols,rows)
        with pytest.raises(ValueError):
            load_matrix(path)


def test_end_to_end_with_complete_synthetic_release_and_corrupt_score(tmp_path,monkeypatch):
    import review_carrera_rna as reviewer
    import score_gupta_rna_stock as original
    from export_carrera_gene_matrix import save_gene_matrix
    from score_carrera_pol2_addendum import score_gene
    from score_dusp6_gse282654 import median_ratio_factors

    source = reviewer.RESULTS
    seal,roster,predictions,edits,pulse = reviewer.fixed_forecasts()
    files = [*reviewer.PINS,'foxo3_pol2_pulse_forecast.json.gz','foxo3_clearance_bounds.json.gz',
             *[stem+'.json.gz' for stem in reviewer.ARMS.values()]]
    for name in files:
        (tmp_path/name).symlink_to(source/name)
    monkeypatch.setattr(reviewer,'RESULTS',tmp_path)
    rng=np.random.default_rng(42)
    ids=seal['target_ids']
    counts={ids[g]:rng.uniform(15,150,12).tolist() for g in roster if g!='RASGRP3'}
    counts[ids['PLCG2']][0]=0.
    tpm={g:(np.array(x)*np.linspace(.75,1.5,12)).tolist() for g,x in counts.items()}
    records={r:{'abundance_sha256':sha256(r.encode()).hexdigest()} for r in RUNS}
    manifest=dict(study='E-MTAB-9881',accessions=RUNS,titles=reviewer.TITLES,genes=len(counts),
                  library_abundance_sha256={r:v['abundance_sha256'] for r,v in records.items()},
                  index_metadata_sha256=seal['sha256_index_metadata'],table_sha256={})
    for name,table in [('estimated_fragment_counts.tsv.gz',counts),('transcript_summed_TPM.tsv.gz',tpm)]:
        save_gene_matrix(tmp_path/name,RUNS,table)
        manifest['table_sha256'][name]=sha256((tmp_path/name).read_bytes()).hexdigest()
    (tmp_path/'gene-matrix-manifest.json').write_text(json.dumps(manifest))

    # Run the released primary scorer on a synthetic aggregate. Supply its real
    # frozen index identity while keeping every real RNA measurement out of this test.
    monkeypatch.setattr(original,'aggregate_transcripts',lambda *args:(counts,tpm,records))
    checksum=original.checksum
    monkeypatch.setattr(original,'checksum',lambda p:seal['sha256_index_metadata'] if p==tmp_path/'index.json' else checksum(p))
    primary_path=tmp_path/'flat90_gupta_stock_score.json.gz'
    monkeypatch.setattr(original,'SCORE',primary_path)
    arguments=['scorer','score',str(tmp_path),str(tmp_path)]
    for arm,stem in reviewer.ARMS.items():
        if arm!='pol2':
            arguments.extend(['--arm',f'{arm}={source/(stem+".json.gz")}'])
    monkeypatch.setattr(sys,'argv',arguments)
    original.main()
    primary=reviewer.document(primary_path)
    pulse_scores=score_gene(primary['genes']['FOXO3'],primary['summary'],pulse['primary_log2'])
    pulse_path=tmp_path/'flat90_gupta_pol2_score.json'
    pulse_path.write_text(json.dumps(dict(sensitivity=pulse_scores,score_sha256=checksum(primary_path),
            secondary_freeze_sha256=reviewer.PINS['flat90_gupta_pol2_addendum.json'])))
    pol2_from_source={g:predictions['pol2'][i].tolist() for i,g in enumerate(roster)}
    source_arms={'candidate':pol2_from_source,**{a:{g:predictions[a][i].tolist() for i,g in enumerate(roster)}
                                                 for a in ('constant','parent')}}
    panels={'all':primary['groups']['primary'],'changed':edits['pol2'],'persistent_misses':seal['repeat_misses']}
    pol2_scores={}
    for method,table,factors in [('primary',tpm,median_ratio_factors(list(tpm.values()))),
                                 ('estimated_counts',counts,median_ratio_factors(list(counts.values()))),('unscaled_TPM',tpm,[1.]*12)]:
        observations={g:original.guide_contrasts(table[ids[g]],factors) for g in primary['groups']['primary']}
        pol2_scores[method]={guide:{p:original.evaluate(source_arms,{g:d[guide] for g,d in observations.items()},members,[1,2,3])
                            for p,members in panels.items()} for guide in next(iter(observations.values()))}
    (tmp_path/'pol2_transient_carrera_transfer.json.gz').write_bytes(gzip.compress(json.dumps(dict(summary=pol2_scores,
        original_score_sha256=checksum(primary_path),frozen_prediction_sha256=checksum(tmp_path/'pol2_transient_carrera.json.gz'))).encode()))
    destination=tmp_path/'test-review.json.gz'
    monkeypatch.setattr(sys,'argv',['review',str(tmp_path),'--output',str(destination)])
    reviewer.main()
    release=reviewer.document(destination)
    assert len(release['panels']['primary'])==87
    assert release['verified_metric_records']==1695
    assert release['unselected_FOXO3_pulse_sensitivity']['n']==112
    pulse_scores['primary']['guide_balanced']['across_post_EGF']['mae']+=.1
    corrected=reviewer.document(pulse_path)
    corrected['sensitivity']=pulse_scores
    pulse_path.write_text(json.dumps(corrected))
    with pytest.raises(ValueError,match='disagreement in mae'):
        reviewer.main()
