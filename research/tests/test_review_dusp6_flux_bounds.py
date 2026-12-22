"""Manufactured LP and concentration/amount conversion checks."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from review_dusp6_flux_bounds import maximum_concentration, meter_residuals


def test_lp_can_consume_only_existing_phosphate_and_respects_irreversibility():
    # One P2 molecule can dissociate into two P, never the reverse here.
    column = np.array([[2.], [-1.]])
    assert maximum_concentration(column, [0.1, 0.2], 0, [(0, None)]) == pytest.approx(.5)
    assert maximum_concentration(column, [0.1, 0.2], 1, [(0, None)]) == pytest.approx(.2)
    assert maximum_concentration(column, [0.1, 0.2], 1, [(None, None)]) == pytest.approx(.25)


def test_ppi_and_ntp_validate_amount_separately_from_concentration():
    measured = {'NTP': .5, 'NDP': .01, 'PPi_accounting': .02, 'protein_birth_meter': 1e-18}
    volume_L = 5e-12
    extent_M = 2e-6
    endpoint = dict(measured)
    endpoint.update(NTP=.5-760*extent_M, NDP=.01+760*extent_M,
                    PPi_accounting=.02+381*extent_M, protein_birth_meter=1e-18+extent_M*volume_L)
    assert max(abs(v) for v in meter_residuals(measured, endpoint, volume_L).values()) < np.spacing(measured['NTP'])
