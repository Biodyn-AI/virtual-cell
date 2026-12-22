from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_feng_protein import global_summary,channel_map,unique_backbone,localized_site,comparisons


def test_global_rollup_counts_backbones_once_and_reports_missing_channels():
    rows = [('FLMECR',{'x':1.,'y':None}),('FLMECR',{'x':3.,'y':1.}),
            ('GPS',{'x':-4.,'y':None})]
    summary = global_summary(rows,['x','y'])
    assert summary['site_free']['x']==2.
    assert summary['all']['x']==-1.
    assert summary['all']['y']==1.
    assert summary['omit_backbone']['FLMECR']['y'] is None
    assert summary['per_backbone']['GPS']=={'x':-4.,'y':None}


def test_paired_channels_and_sequence_mapping_before_score():
    pairs = channel_map([None,'EGF_0.0+mAB225_R1','EGF_0.00_R1','EGF_1_R1',
                         'EGF_0.00_R2','EGF_3_R2'],'dose')
    assert pairs=={'1/R1':('EGF_1_R1','EGF_0.00_R1'),'3/R2':('EGF_3_R2','EGF_0.00_R2')}
    with pytest.raises(ValueError,match='study panel'):
        channel_map([],'inhibitor')
    proteins = {'target':'MFLMECRT','other':'FLMEARS'}
    assert unique_backbone('K.FLM*ECR.N','target',proteins)=='FLMECR'
    assert unique_backbone('R.FLM.E','target',proteins) is None
    assert localized_site('T37t',60,60)=='T37'
    assert localized_site('T37tT46t',75,60) is None
    assert localized_site('T37t',45,60) is None


def test_score_keeps_single_plex_dose_explicit_and_converts_model_folds_once():
    archive = {'minutes':[0.,4.],'folds':{
        '1.0':{'matched_untreated':{'EIF4EBP1':[1.,2.]}},
        '3.0':{'matched_untreated':{'EIF4EBP1':[1.,4.]}}}}
    out = comparisons({'1/R1':.5,'3/R1':1.5,'3/R2':2.5},{'model':archive},'dose','EIF4EBP1')
    assert out['mae']=={'model':.25,'constant':1.25}
    assert out['replicated_mae']=={'model':0.,'constant':2.}
    assert out['n_rep']=={1.:1,3.:2}
