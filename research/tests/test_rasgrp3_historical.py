from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_collateral_is_evaluated_only_on_other_complete_qualified_genes():
    from score_rasgrp3_historical import score_panel
    observed={'RASGRP3':[0.,-.4,.2],'A':[0.,.1,.2],'B':[0.,None,.3]}
    parent={'RASGRP3':[0.,.1,.1],'A':[0.,.2,.1],'B':[0.,.2,.2]}
    revised={'RASGRP3':[0.,-.2,-.2],'A':[0.,.1,.1],'B':[0.,.2,.2]}
    scored=score_panel(observed,parent,revised,[1,2])
    assert scored['genes']==['A','RASGRP3']
    assert scored['others']['native']==pytest.approx(.1)
    assert scored['others']['revised']==pytest.approx(.05)
    assert scored['max_other_forecast_change_log2']==pytest.approx(.1)
    assert scored['rasgrp3']['mae']['revised']==pytest.approx(.3)
