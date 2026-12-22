from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_only_six_of_nine_native_total_proteins_have_one_translation_owner():
    import libsbml
    from forecast_tgfb_emt_protein import total_weights
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    path=Path('/dev/shm/vhcell-ancestral-expression/pol2-transient.xml')
    if not path.is_file():
        pytest.skip('Needs the source-verified staged MCF10A model')
    xml=path.read_text()
    doc=libsbml.readSBMLFromString(xml)
    # Validate the projection against the floating-state order used by the actual solver.
    species=ConcentrationRHS(xml,{s:0. for s in LIGANDS}).species
    weights=total_weights(doc.getModel(),species)
    assert set(weights)=={'DUSP6','FOS','MYC','ATR','EIF4EBP1','GRB2'}
    assert {g:sum(array>0) for g,array in weights.items()}=={'DUSP6':3,'FOS':5,'MYC':1,'ATR':2,'EIF4EBP1':4,'GRB2':120}


def test_public_simulator_preserves_its_original_protein_vectors_and_rejects_disagreeing_owners():
    import numpy as np
    from simulate_mcf10a_tgfb_response import merged_proteins
    standard={'MYC':np.array([1.,0.])}
    assert merged_proteins(standard,None,None,['cMyc','ATR']) is standard
    def extra(model, ids):
        return {'MYC':np.array([1.,0.]), 'ATR':np.array([0.,1.])}
    merged=merged_proteins(standard,extra,None,['cMyc','ATR'])
    assert len(standard)==1 and len(merged)==2
    with pytest.raises(ValueError):
        merged_proteins(standard,lambda m,s:{'MYC':np.array([0.,1.])},None,['a','b'])
