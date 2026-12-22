from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_partition_receptor_accounts_for_homodimer_copies_and_internal_complexes():
    from forecast_met_receptor_adaptation import receptor_groups
    records={'Met':1.,'Met_Met':2.,'pHGF_Met_Met':2.,'pHGF_Met_Metint_G2_SOS':2.}
    g=receptor_groups(records,'Met')
    assert g['surface']=={'Met':1.,'Met_Met':2.,'pHGF_Met_Met':2.}
    assert g['internal']=={'pHGF_Met_Metint_G2_SOS':2.}
    assert g['free']=={'Met':1.}
    assert set(g['surface']).isdisjoint(g['internal'])
    with pytest.raises(ValueError,match='receptor'):
        receptor_groups({'Met':2.,'Metint':2.},'Met')


def test_aggregate_dag_counts_transient_bound_pools_without_creating_lipid():
    from forecast_egf_dag_lipid import dag_projection
    molecules=['DAG','DAG_GRP','RasD_DAG_GRP','DAG_PKC','RKIP_DAG_PKC']
    amounts={s:i+1. for i,s in enumerate(molecules)}
    assert dag_projection(amounts)=={'free':1.,'total':15.}
    with pytest.raises(ValueError,match='DAG'):
        dag_projection({'DAG':1.})


def test_lipid_score_uses_physical_stocks_for_excess_shape_and_matched_vehicle_for_fold():
    from score_egf_dag_lipid import compare_lipid
    # Constant induced amount against a changing reference produces variable folds.
    c=compare_lipid([4.,8.],[2.,6.],[3.,7.],[1.,5.])
    assert c['shape_mae']==pytest.approx(0)
    assert c['fold_mae']>0
    assert c['sign_concordance']==2
