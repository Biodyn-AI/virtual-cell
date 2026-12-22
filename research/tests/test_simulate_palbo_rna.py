import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from simulate_palbo_rna import protocol_clocks


def test_direct_protocol_returns_clocks_and_always_runs_through_switch():
    assert protocol_clocks([120.,0.,.5,48.]) == ([0.,.5,48.,120.],[0.,30.,1440.],[0.,1440.,5760.])
    assert protocol_clocks([3.]) == ([3.],[0.,180.],[])
    assert protocol_clocks([0.]) == ([0.],[0.],[])
    for invalid in ([],[float('nan')],[-.1]):
        with pytest.raises(ValueError):
            protocol_clocks(invalid)
