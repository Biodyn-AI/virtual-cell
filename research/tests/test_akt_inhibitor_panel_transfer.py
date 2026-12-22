from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_disjoint_lincs_donor_block_uses_the_opposite_physical_plates():
    from forecast_akt_inhibitor_panel import empirical_curves
    measured={k:{'RHEB':{'3:0.04':low,'3:1.11':near}} for k,low,near in
              [('alpelisib',.1,.2),('buparlisib',.3,.4),('GDC-0941',.8,1.1)]}
    mk=empirical_curves(measured,'MK2206',['RHEB'])
    assert mk['disjoint_nominal']['RHEB']['3:0.04']==pytest.approx(.2)
    assert mk['all_nominal']['RHEB']['3:0.04']==pytest.approx(.3)
    akti=empirical_curves(measured,'AKTi12',['RHEB'])
    assert akti['disjoint_near']['RHEB']['3:0.04']==pytest.approx(1.1)


def test_held_panels_equal_weight_genes_and_select_only_primary_dose():
    from score_akt_inhibitor_panel import summarize
    obs={'RHEB':{'3:3.33':{'observed':.2,'plates':{'a':.1,'b':.3}},
                 '24:3.33':{'observed':-.2,'plates':{'a':-.2}},
                 '3:10.0':{'observed':9.,'plates':{'a':9.}}}}
    forecast={'primary_dose_uM':{'AKTi12':3.33},'panels':{'RHEB':['RHEB']},'predictions':{'AKTi12':{
              'constant':{'RHEB':{k:0 for k in obs['RHEB']}},'native':{'RHEB':{k:.1 for k in obs['RHEB']}}}}}
    summary=summarize(obs,forecast,'AKTi12')
    assert summary['primary']['RHEB']['mae']['native']==pytest.approx(.2)
    assert summary['primary_3h']['RHEB']['mae']['native']==pytest.approx(.1)
    assert summary['primary_24h']['RHEB']['mae']['native']==pytest.approx(.3)


def test_repeatability_predicts_each_plate_from_other_physical_plates():
    from review_akt_panel_repeatability import held_repeats
    experiment={'3:1.0':{'plates':{'one':.1,'two':.2,'three':.3}},
                '24:1.0':{'plates':{'one':-.2,'two':.3}}}
    measured=held_repeats(experiment)
    assert measured['3:1.0']['held_mae']==pytest.approx(.1)
    assert measured['24:1.0']['held_mae']==pytest.approx(.5)
    assert measured['3:1.0']['all_same_sign']
    assert not measured['24:1.0']['all_same_sign']
