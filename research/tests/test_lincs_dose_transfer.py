from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_lincs_dose_transfer import plate_contrasts, summarize


def test_each_plate_uses_its_own_vehicle_and_composition():
    genes={'1':{'a':3.,'b':5.,'t':6.},'2':{'a':8.,'b':8.,'t':8.},'3':{'a':1.,'b':1.,'t':2.}}
    design={'p':{'DMSO':['a','b'],'drug':{'1':'t'},'hours':3}}
    raw,centered=plate_contrasts(genes,design)
    assert raw['p']['1']=={'1':2,'2':0,'3':1}
    assert centered['p']['1']=={'1':1,'2':-1,'3':0}


def test_averages_clocks_within_each_gene_before_panel_and_counts_wins():
    observed={'A':[.2,.4],'B':[1,3]}
    arms={'constant':{'A':[0,0],'B':[0,0]},'dose':{'A':[.2,.4],'B':[2,2]}}
    s=summarize(['A','B'],observed,arms)
    assert s['scores']['dose']['mae']==pytest.approx(.5)
    assert s['scores']['constant']['mae']==pytest.approx(1.15)
    assert s['scores']['dose']['wins']==2
