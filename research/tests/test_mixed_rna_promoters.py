import json
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
rr=pytest.importorskip('roadrunner')
from fit_erk_rna_response import background
from vhcell.broad_rna_promoters import build_broad_rna_sbml
from vhcell.erk_rna_response import apply_erk_rna_response
from vhcell.mixed_rna_promoters import mixed_rna_sbml


def test_mixed_laws_average_actual_birth_rates_at_multiple_states():
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').exists():
        pytest.skip('Pinned source lives on compute server')
    base=background()
    gains=json.loads((ROOT/'results/erk_broad_rna_fit.json').read_bytes())['gains']
    models=[rr.RoadRunner(s) for s in (build_broad_rna_sbml(base,16.,.0625)[0],
            apply_erk_rna_response(base,gains),mixed_rna_sbml(base,gains,16.,.0625))]
    for activity,foxo,erk,ap1 in [(0.,0.1,0.,0.),(.5,20.,50.,10.),(1.,1000.,20.,100.)]:
        arrays=[]
        for m in models:
            for name,x in [('dusp6_inducible_activity',activity),('FOXOnuc',foxo),('ppERKnuc',erk),('pcFos_cJun',ap1)]:
                m['['+name+']']=x
            arrays.append(np.asarray(m.model.getReactionRates()))
        np.testing.assert_allclose(arrays[2],(arrays[0]+arrays[1])/2,atol=1e-30,rtol=1e-12)
