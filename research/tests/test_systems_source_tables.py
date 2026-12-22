"""Checks for complete, comparable publication tables."""
import pytest
from scripts import systems_source_tables as tb


def row(**overrides):
    record = dict(model='731.coupled',comparison='direct',draws=16384,winner='prior',
                  loss=.2,rival_loss=.25,omissions=[.01,.02],gain=.05,
                  lower_97_5=.01,upper_97_5=.08,lower_98_75=-.002,upper_98_75=.09)
    record.update(overrides)
    return record


def test_omissions_strict_and_multiple_resample_sizes():
    assert tb.judge([row()],'97_5')['pass']
    assert not tb.judge([row()],'98_75')['pass']
    assert not tb.judge([row(omissions=[0.,.1])],'97_5')['pass']
    assert not tb.judge([row(),row(draws=65536,lower_97_5=-.01)],'97_5')['pass']
    assert tb.judge([row(lower_97_5=-.05,upper_97_5=-.01)],'97_5')['adverse']
    with pytest.raises(ValueError):
        tb.judge([row(),row()],'97_5')


def test_scope_and_controls():
    assert tb.expected(722,'matched_protein')[0]=='719.wide_filter_translated'
    assert tb.expected(722,'matched_rna')[1]=='717.concord_strict_main'
    assert tb.expected(723,'GSE152409_2880_missing')==['720.late_masked']
    assert tb.expected(729,'OHSU')==['720.late_masked']
    assert tb.expected(732,'protein_modeled')==['731.coupled','726.coupled']
    assert tb.expected(732,'matched_protein_peers')==['731.coupled','726.coupled']


def test_rows_and_completeness():
    record = row()
    result = tb.compact('OHSU_coding',record)
    assert result['omission_min']==.01 and result['omission_positive']==2
    assert 'omissions' in record and 'omissions' not in result
    assert tb.missing(['zero','foo','bar'],'bar',[row(comparison='foo'),row(comparison='zero')])==set()
    assert tb.missing(['zero','foo','bar'],'bar',[row(comparison='foo')])=={'zero'}
    with pytest.raises(ValueError):
        tb.missing(['zero','foo','bar'],'bar',[row(comparison='foo')]*2)


def test_pooled_decision_veto():
    group = ['GSE69822_coding','OHSU_coding','GSE152409_coding','GSE282654_coding']
    success = {p:[row()] for p in group}
    assert tb.contrast(success,group,2,'97_5')['pass']
    success[group[-1]] = [row(lower_97_5=-.01,upper_97_5=.03)]
    assert tb.contrast(success,group,2,'97_5')['pass']
    success[group[-1]] = [row(lower_97_5=-.02,upper_97_5=-.01)]
    assert not tb.contrast(success,group,2,'97_5')['pass']
    del success[group[0]]
    assert tb.contrast(success,group,2,'97_5')['pass'] is False
