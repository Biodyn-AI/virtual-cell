"""Require exact reaction products and distinguish receptor-specific from shared exchange."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_met_parallel_routes import classify_catalysis, unique_rate


def test_native_catalyses_and_unrelated_binding():
    plc='pHGF_Met_Met_PLCg'
    assert classify_catalysis(plc+'_PIP2',{plc:1.,'DAG':1.,'IP3':1.})=='met_plc'
    pi='pHGF_Met_HGF_Met_PI3K2'
    assert classify_catalysis(pi+'_PIP',{pi:1.,'PI3P':1.})=='met_pi3k2'
    assert classify_catalysis('RasD_DAG_GRP',{'RasT':1.,'DAG_GRP':1.})=='shared_rasgrp'
    assert classify_catalysis('pEE1E1_PLCg_PIP2',{'pEE1E1_PLCg':1.,'DAG':1.,'IP3':1.}) is None
    with pytest.raises(ValueError,match='products'):
        classify_catalysis(plc+'_PIP2',{plc:1.,'DAG':1.,'IP3':2.})


def test_unique_mass_action_parameter():
    assert unique_rate('k331 * Substrate * Cytoplasm','Substrate',{'k331':1})=='k331'
    with pytest.raises(ValueError,match='unique'):
        unique_rate('k331 * Substrate * Cytoplasm','Substrate',{'k331':2})
