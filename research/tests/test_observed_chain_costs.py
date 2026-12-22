"""A change in translation cost must affect the six currency terms exactly once."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from simulate_ieg_translation_metabolism import finite_rhs,core,ROLE_STATES,NAMES
from simulate_mcf10a_kinase_response import observed_chain_costs
from vhcell.ieg_translation_demand import chain_cost


def test_average_isoform_lengths_adjust_dusp6_and_other_proteins_together():
    lengths={'DUSP6':381,'FOS':380}
    means={'DUSP6':350.5,'FOS':361.2}
    costs={g:{'ATP_to_AMP':v,'GTP_to_GDP':2*(v-1.)} for g,v in means.items()}
    rates={'DUSP6':1e-21,'FOS':2e-21}
    state=np.array([.001]*28+[0.,0.]);volume=5.25e-12
    common=(core.nominal_parameters(),lambda _:rates,volume,lengths,True)
    base=finite_rhs(*common)(0.,state)
    new=finite_rhs(*common,chain_costs=costs)(0.,state)
    delta=sum(rates[g]*(means[g]-lengths[g]) for g in lengths)*60/volume
    change=np.zeros_like(base)
    for name,scale in [('ATP',-1),('AMP',1),('PPi',1),('GTP',-2),('GDP',2),('Pi',2)]:
        change[NAMES.index(ROLE_STATES[name])]=scale*delta
    np.testing.assert_allclose(new-base,change,rtol=1e-7,atol=1e-19)
    with pytest.raises(ValueError):
        finite_rhs(*common,chain_costs={'FOS':chain_cost(380)})
    costs['FOS']['GTP_to_GDP']=0.
    with pytest.raises(ValueError):
        finite_rhs(*common,chain_costs=costs)


def test_audited_libraries_keep_canonical_identifiers_and_fractional_costs():
    import simulate_ieg_translation_metabolism as finite
    ledger,_=finite.load_reference_ledger()
    refs={g:ledger['references'][g][finite.REFERENCE_IDS[g][0]] for g in finite.GENES}
    refs.update(finite.extra_chain_references())
    costs,receipt=observed_chain_costs(2,refs)
    assert len(costs)==9 and receipt['library']=='rep2ENCSR813UIT'
    assert costs['DUSP6']['ATP_to_AMP']==pytest.approx(373.4102564102564)
    assert costs['ATR']==refs['ATR']['per_chain']
    with pytest.raises(ValueError):
        observed_chain_costs(3,refs)
