"""Checks for combining the four independent prediction engines."""
import numpy as np
import pytest

from scripts import repeat_percentile_pipeline as pipeline
from scripts.repeat_percentile_cell_weights import BASE
from scripts.repeat_percentile_two_receivers import PUBLIC
from scripts.repeat_review_predict import INPUTS, TARGETS


def packet():
    return dict(x=np.ones((128,6),int), y=np.ones((128,6),int), ref=np.arange(128),
                query=np.ones((4,6),int), ids=np.arange(128,132))


def blocks(p):
    def group(names):
        return dict(ids=p['ids'], names=np.array(names),
                    pred=np.stack([np.full((4,6),BASE.index(k)/100 if k in BASE else .99)
                                   for k in names]))
    early=group(BASE[:34]+BASE[40:44])
    cohort=group(BASE[54:61]+BASE[65:68])
    early['excluded_ids']=cohort['excluded_ids']=np.array([],int)
    public=dict(**group(PUBLIC),ref=p['ref'])
    matched=dict(ids=p['ids'],markers=np.array(TARGETS),held=np.full((2,128,6),.33),
                 excluded_ids=np.array([],int))
    for k in ('context64','context96','cross_matched'):
        matched[k]=np.full((4,6),BASE.index(k)/100)
    return early,cohort,matched,public


def test_order_and_marker_names():
    p=packet()
    converted=pipeline.matched_input(p)
    assert converted['inputs'].tolist()==list(INPUTS)
    assert converted['targets'].tolist()==list(TARGETS)
    np.testing.assert_array_equal(converted['reference_ids'],p['ref'])
    inputs=pipeline.assemble(p,*blocks(p))
    assert inputs['labels'].tolist()==BASE
    for i,forecast in enumerate(inputs['forecasts']):
        np.testing.assert_array_equal(forecast,np.full((4,6),i/100))
    np.testing.assert_array_equal(inputs['held'],np.full((2,128,6),.33))


def test_restore_short_context_only():
    p=packet()
    p['query']=np.insert(p['query'],1,0,axis=0)
    p['ids']=np.insert(p['ids'],1,145)
    selected=pipeline.visible(p)
    assert selected['ids'].tolist()==[128,129,130,131]
    terms=blocks(selected)
    with pytest.raises(ValueError):
        pipeline.assemble(p,*terms)
    terms[0]['excluded_ids']=np.array([145])
    assert pipeline.assemble(p,*terms)['query'].shape==(4,6)


@pytest.mark.parametrize('bad',['hidden','ids','ref','markers','missing','reorder','held','nan','extra'])
def test_guard_against_mixed_or_incomplete_runs(bad):
    p=packet()
    early,cohort,matched,public=blocks(p)
    if bad=='hidden':
        p['truth']=p['query']
    if bad=='ids':
        early['ids']=p['ids'][::-1]
    if bad=='ref':
        public['ref']=p['ref'][::-1]
    if bad=='markers':
        matched['markers']=matched['markers'][::-1]
    if bad=='missing':
        cohort['names']=cohort['names'][:-1]
    if bad=='reorder':
        early['names']=early['names'][::-1]
    if bad=='held':
        matched['held']=matched['held'][:,1:,:]
    if bad=='nan':
        public['pred'][-1,0,1]=np.nan
    if bad=='extra':
        matched['truth']=p['query']
    with pytest.raises(ValueError):
        pipeline.assemble(p,early,cohort,matched,public)
