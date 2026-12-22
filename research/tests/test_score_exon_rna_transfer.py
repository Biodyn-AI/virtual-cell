import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import score_exon_rna_transfer as assay


def test_core_main_single_symbol_probes_require_complete_assignment():
    rows = (b'!platform_table_begin\nID\tgene_assignment\tlevel\tprobeset_type\n'
            b'1\tNM_a // EGFR /// NM_b // EGFR\tcore\tmain\n'
            b'2\tNM_a // EGFR /// NM_b // OTHER\tcore\tmain\n'
            b'3\tNM_a // EGFR /// ---\tcore\tmain\n'
            b'4\tNM_a // EGFR\textended\tmain\n'
            b'5\tNM_a // EGFR\tcore\tcontrol\n!platform_table_end\n')
    mapping, digest, count = assay.core_probe_ids(io.BytesIO(rows),['EGFR'])
    assert mapping=={'EGFR':['1']} and count==5 and len(digest)==64


def test_group_means_before_own_probe_ratio_and_no_negative_clipping():
    assert assay.probe_log_folds([1.,3.,2.,6.,8.],[0,0,20,20,40],[0,20,40]) == pytest.approx([0,1,2])
    assert assay.probe_log_folds([0.,0.,2.,6.,8.],[0,0,20,20,40],[0,20,40]) is None
    assert assay.probe_log_folds([1.,3.,-2.,2.,8.],[0,0,20,20,40],[0,20,40]) is None


def test_study_specific_groups_keep_singleton_times_and_biological_triplicates():
    _,m,l,_=assay.sample_groups('GSE53405')
    assert m.count(120)==m.count(240)==1 and m.count(20)==2
    assert [t for t in assay.CONFIG['GSE53405'][0] if {r for k,r in zip(m,l) if k==t}==set(l)]==[0,20,40,60]
    _,m,l,_=assay.sample_groups('GSE24391')
    assert len(m)==21 and all(m.count(t)==3 for t in assay.CONFIG['GSE24391'][0]) and set(l)==set('ABC')


def test_partial_frozen_arms_fail_before_annotation_or_target_read(monkeypatch):
    import json
    monkeypatch.setattr(assay,'read_core_annotation',lambda:pytest.fail('outcome acquired before lock'))
    times,prep,dose,*_=assay.CONFIG['GSE53405']
    document=dict(series='GSE53405',rna_minutes=times,deprivation_hours=prep,bolus_nM=dose,
                  models={'selected':{g:{'rna_fold':[1.]*6} for g in assay.GENES}})
    raw=json.dumps(document).encode()
    with pytest.raises(ValueError,match='SIX_FROZEN'):assay.evaluate(raw,assay.sha(raw),'GSE53405')
    with pytest.raises(ValueError,match='CHECKSUM'):assay.evaluate(raw,'wrong','GSE53405')
