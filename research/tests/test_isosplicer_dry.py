"""Recorder/AST fixtures only; no actual gene construction or native import."""
import hashlib
import math

import pytest
from vhcell.isosplicer_dry import CMERecorder,select_functions,canonical_reactions


def model():
    item=CMERecorder(name='toy');item.defineSpecies(['A','B','C']);return item


def test_recorder_keeps_raw_species_order_one_based_ids_and_exact_initial_counts():
    item=model();item.addParticles(species='A',count=7)
    assert item.species_id==['A','B','C'] and item.particleMap=={'A':1,'B':2,'C':3}
    assert item.initial_counts=={'A':7,'B':0,'C':0} and item.volume is None
    assert not hasattr(item,'save') and not hasattr(item,'runSolver')


@pytest.mark.parametrize('count',[True,-1,1.5,2**31])
def test_invalid_or_unrecordable_particle_counts_reject(count):
    with pytest.raises(ValueError):model().addParticles(species='A',count=count)


def test_undefined_duplicate_species_and_unsupported_volume_fail_closed():
    item=model()
    with pytest.raises(ValueError):item.defineSpecies(['A'])
    with pytest.raises(ValueError):item.addParticles(species='unknown',count=1)
    with pytest.raises(ValueError):CMERecorder(volume=1e-15)


@pytest.mark.parametrize('rate',[math.nan,math.inf,-1.,True,'1'])
def test_finite_nonnegative_numeric_rate_contract(rate):
    with pytest.raises(ValueError):model().addReaction(reactant='A',product='B',rate=rate)


def test_native_exact_duplicate_accounting_preserves_raw_calls_without_conversion():
    item=model()
    item.addReaction(reactant=('A','B'),product='C',rate=2.)
    item.addReaction(reactant=('A','B'),product='C',rate=2.)
    assert len(item.raw_reaction_calls)==2 and len(item.reactions)==1
    assert item.exact_duplicate_calls==[1] and item.reactions[0]['rate']==2.
    assert item.reactions[0]['reactant']==('A','B')


def test_empty_string_products_are_deletions_but_empty_or_unary_reactant_tuples_are_unsafe():
    item=model();item.addReaction(reactant='A',product='',rate=1.)
    for reactant in [(),('A',),('A','unknown')]:
        with pytest.raises(ValueError):item.addReaction(reactant=reactant,product='B',rate=1.)


def test_canonical_signature_does_not_reorder_raw_calls_or_drop_multiplicity():
    item=model();item.addReaction(reactant=('B','A'),product=('C','B'),rate=.1)
    first=dict(item.reactions[0]);signature=canonical_reactions(item.reactions)
    assert item.reactions[0]==first
    assert signature[0]['reactants']==['A','B'] and signature[0]['rate_hex']==float(.1).hex()


def test_only_pinned_selected_definitions_compile_and_top_level_is_not_executed():
    source=b'''raise RuntimeError("top level must never run")
def allowed():
    return 7
def forbidden():
    raise RuntimeError("excluded")
'''
    namespace,proof=select_functions(source,hashlib.sha256(source).hexdigest(),{'allowed'}, {})
    assert namespace['allowed']()==7 and 'forbidden' not in namespace
    assert proof['top_level_code_executed']==0
    with pytest.raises(ValueError):select_functions(source,'0'*64,{'allowed'}, {})


def test_decorated_missing_duplicate_or_shadowed_selected_functions_reject():
    for source in [b'@unsafe\ndef allowed(): pass\n',b'def other(): pass\n',
                   b'def allowed(): pass\ndef allowed(): pass\n',b'def allowed(): pass\nallowed=3\n']:
        with pytest.raises(ValueError):select_functions(source,hashlib.sha256(source).hexdigest(),{'allowed'}, {})


def test_selected_default_expressions_cannot_execute_during_compilation():
    calls=[];source=b'def allowed(value=unsafe()): pass\n'
    with pytest.raises(ValueError):
        select_functions(source,hashlib.sha256(source).hexdigest(),{'allowed'},{'unsafe':lambda:calls.append(1)})
    assert calls==[]


def test_dry_runtime_gate_rejects_unreviewed_or_native_authorized_protocol():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).parents[1]/'scripts/check_isosplicer_dry.py'
    spec=importlib.util.spec_from_file_location('dry_gate',path);driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    for plan in [{},{'status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED'},
                 {'status':'FROZEN_ROOT_REVIEWED','native_engine_authorized':True}]:
        with pytest.raises(ValueError):driver.validate_plan(plan)


def test_dry_wrapper_sets_hash_seed_before_startup_and_never_invokes_native_runner():
    from pathlib import Path
    text=(Path(__file__).parents[1]/'scripts/run_isosplicer_dry.sh').read_text()
    assert 'PYTHONHASHSEED=0' in text and '/usr/bin/env -i' in text
    assert '--kill-after=5s 30' in text and 'scripts/check_isosplicer_dry.py run' in text
    assert 'reproduce_lm_conformance.py run' not in text and 'runGene.py' not in text
