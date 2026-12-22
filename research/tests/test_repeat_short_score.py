"""Synthetic family 215 scoring. No calibration or outcome from any acquisition."""
from hashlib import sha256

import numpy as np
import pytest

from scripts import repeat_short_controls as controls
from scripts import repeat_sparse_replay as audit
from scripts import repeat_sparse_score as score
from scripts.repeat_surface_score import median_error


NAMES = [*controls.CONVENTIONAL, *controls.HISTORICAL, *controls.COMPACT, *controls.LIMITED[1:],
         'starting_short', 'stack', 'shape', 'reliability']


def test_complete_frozen_field_and_short_reference_only():
    assert len(NAMES) == 76
    score.check_names(NAMES, protocol=215)
    methods, _ = audit.field(NAMES, protocol=215)
    assert methods[:75] == NAMES[:-1] and methods[-2:] == ['75:stack+shape', 'reliability']
    assert len(set(methods)) == 8401 and sum('reliability' in k for k in methods) == 1
    assert '25:limited+starting_short' in methods
    wrong = NAMES.copy()
    wrong[40], wrong[41] = wrong[41], wrong[40]
    for validate in (score.check_names, audit.field):
        for bad in (wrong, NAMES[1:], NAMES[:-1]+['new'], NAMES[:-2]+['new','reliability']):
            with pytest.raises(ValueError):
                validate(bad, protocol=215)
        with pytest.raises(ValueError):
            validate(NAMES)


def test_both_readers_reject_added_or_overlapping_references(tmp_path):
    for folder in ('calibration','final','outcomes'):
        (tmp_path/folder).mkdir()
    source = tmp_path/'calibration'/'mock.npz'
    ids = np.arange(768)
    valid = dict(ids=ids, reference_ids=np.arange(768,784), x=np.ones((16,7), int),
                 query=np.ones((768,7), int), y=np.zeros((16,6),int))
    # Keep these low-level shape tests small. The full label set is checked separately.
    cdf = np.full((3,768,6,64), .5, dtype='f4')
    bank = dict(methods=['rival','other','reliability'], entries={'mock':sha256(cdf).hexdigest()},
                cli={'mock':sha256(cdf[-1]).hexdigest()})
    np.savez(tmp_path/'outcomes'/source.name, ids=ids, y=np.zeros((768,6),int))
    def store(packet):
        np.savez(source,**packet)
        np.savez_compressed(tmp_path/'final'/source.name, names=bank['methods'], ids=ids, cdf=cdf,
                            source=sha256(source.read_bytes()).hexdigest())
    def replay():
        return audit.donor(tmp_path,'mock',bank,np.random.default_rng(20261214215),protocol=215)
    store(valid)
    assert score.read_panel(tmp_path,source,bank,protocol=215)[1].shape == (768,6)
    assert replay()[0].shape == (6,4)
    for bad in (dict(valid,reference_ids=np.arange(16)), dict(valid,extra=np.zeros((112,6),int)),
                dict(valid,reference_ids=np.arange(768,896),x=np.ones((128,7),int),y=np.ones((128,6),int)),
                dict(valid,y=np.zeros((16,7),int)), dict(valid,query=np.zeros((768,7),int))):
        store(bad)
        with pytest.raises(ValueError):
            score.read_panel(tmp_path,source,bank,protocol=215)
        with pytest.raises(ValueError):
            replay()


def test_replay_all_endpoints_and_summary(tmp_path):
    rng = np.random.default_rng(512)
    panels = {tmp_path/f'mock{i}.npz':(np.sort(rng.random((76,9,6,64),dtype='f4'),axis=-1),
                                     rng.integers(30,size=(9,6))) for i in range(3)}
    for cdf,_ in panels.values():
        for key in ('log','rank','clr'):
            cdf[NAMES.index('neighbors_'+key+'_40')] = cdf[0]
    study = score.measure(list(panels),['2','1','2'],NAMES,panels.__getitem__,
                          draws=32,marker_draws=16,protocol=215)
    methods,extra = audit.field(NAMES,protocol=215)
    order = np.random.default_rng(20261214215)
    rows = [(audit.marker_losses(cdf,y,audit.GRID), median_error(cdf,y),
             audit.shuffled_scores(cdf[-1],y,audit.GRID,order), (y>audit.GRID[-1]).sum(0))
            for cdf,y in panels.values()]
    verified = audit.compare(study,NAMES,methods,extra,rows,32,16,protocol=215)
    assert max(verified['max_absolute_deltas'].values()) < 1e-12
    assert verified['primary']['competitors'] == 8400
    assert verified['unweighted']['competitors'] == 2850
    assert verified['single']['competitors'] == 75
    assert verified['conventional']['competitors'] == 780
    assert verified['batch']['sizes'] == [1,2]
    report = score.report({'Stanford':study,'Berlin':study},{},{},protocol=215)
    assert report['protocol'] == 215 and report['nominee'] == 'reliability'
    table = list(score.summary(report))
    assert len(table) == 26 and {row['site'] for row in table} == {'Stanford','Berlin'}
    assert all(row['nominee']=='reliability' and row['alpha']==.05/(215*216) for row in table)
    assert all(study[key]['seed']==215 for key in ('primary','batch','single','assignment'))
    with pytest.raises(ValueError):
        audit.verify(np.asarray(study['scores']),methods,study['primary'],32,protocol=214)
