"""Verify the frozen cross-fit, diagnostics and aggregation independently."""
import numpy as np
import pytest

from scripts import systems_rna_filter_issue as issue


def test_crossfit_labels_and_support(monkeypatch):
    y = np.arange(60.).reshape(10,6)
    y[0] = np.nan
    groups = np.arange(10)%4
    views = (np.ones((10,6,2,4)),)*3
    visited = []
    def check(inputs,labels,hold,seed,controls):
        assert np.isnan(labels[hold]).all()
        np.testing.assert_equal(labels[~hold],y[~hold])
        visited.append((hold,seed))
        return {'filter':np.full((hold.sum(),6),seed)}
    monkeypatch.setattr(issue,'fit',check)
    bank,truth = issue.crossfit(views,y,groups,32,False)
    for k,(hold,seed) in enumerate(visited):
        np.testing.assert_equal(hold,groups==k)
        np.testing.assert_equal(bank['filter'][hold],seed)
        np.testing.assert_allclose(truth[hold],y[hold]-np.nanmedian(y[~hold],axis=0))
    assert len(visited)==4


def test_missing_group_refused():
    with pytest.raises(ValueError):
        issue.crossfit((),np.zeros((20,6)),np.arange(20)%3,0,False)


def test_same_positions_for_diagnostics():
    y = np.ones((3,4,6))
    y[:,2] = np.nan
    pred = np.zeros_like(y)
    pred[:,2] = 50
    stats = issue.diagnostics(y,{'filter':pred,'direct':pred+.25})
    assert stats['observations']==54
    assert stats['mae']['direct']==.75 and stats['mae']['filter']==1.
    assert stats['clock_mae']['direct']==[.75]*6
    pred[1,3,2] = np.nan
    with pytest.raises(ValueError):
        issue.diagnostics(y,{'filter':pred})


def test_change_gene_order_rejected():
    clock = np.array([0,20,40,60,120,240,480])
    fields = dict(genes=np.array(['A','B']),chromosome=np.array(['1','2']),
                  minutes=clock,channels=['exon','intron','proximal','distal'])
    issue.check_packet(fields,fields['genes'],fields['chromosome'])
    with pytest.raises(AssertionError):
        issue.check_packet(fields,fields['genes'][::-1],fields['chromosome'])
