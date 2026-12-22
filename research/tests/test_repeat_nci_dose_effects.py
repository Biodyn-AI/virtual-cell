"""Separate the evidence from the same pair and the same agent with other partners."""
import numpy as np
import pytest

from scripts import repeat_nci_dose_effects as effects


def test_matching_inputs_and_interventions():
    rng = np.random.default_rng(413)
    names = [f'f{i}' for i in range(76)] + [f'pair_delta_{i}{j}' for i in range(3) for j in range(3)]
    names.extend(f'{axis}_{kind}_{part}' for kind in ('overall','date') for axis in 'ab'
                 for part in ('evidence','effect_0','effect_1','effect_2'))
    original = rng.normal(size=(20,101))
    only_agent = effects.mask(original,names,'agents')
    only_pair = effects.mask(original,names,'pairs')
    only_date = effects.mask(original,names,'dates')
    only_overall = effects.mask(original,names,'overall')
    assert np.array_equal(only_agent[:,:76],original[:,:76])
    assert np.array_equal(only_pair[:,:76],original[:,:76])
    assert np.array_equal(only_agent[:,76:]+only_pair[:,76:],original[:,76:])
    assert np.array_equal(only_date[:,76:]+only_overall[:,76:],only_agent[:,76:])
    assert np.array_equal(only_pair[:,76:85],original[:,76:85])
    assert np.array_equal(only_date[:,-8:],original[:,-8:])
    with pytest.raises(ValueError):
        effects.mask(original,names[::-1],'dates')
    with pytest.raises(ValueError):
        effects.mask(original,names,'wrong')
