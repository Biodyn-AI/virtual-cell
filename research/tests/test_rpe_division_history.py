import numpy as np
import pytest

from rpe_division_history import cohort, collect_prefix, local_predictions, history_labels
from score_rpe_division_history import horizon_labels


def test_each_history_follows_its_own_last_mitosis_and_uses_only_72_past_erk_frames():
    e = np.zeros((3, 578))
    e[0, [30, 144, 217]] = 1
    e[1, 72] = 1
    e[2, 145] = 1
    x = np.tile(np.arange(578), (3, 1)).astype(float)
    x[1] += 2
    ids, age, d = cohort(x, e, 144)
    assert ids.tolist() == [0, 1] and age.tolist() == [0, 12]
    assert d['history'][0, -2] == 19 and d['history'][1, -1] == 1
    assert d['ERK'][0, -4] == np.arange(109,145).mean()
    assert np.allclose(d['ERK'][:, -1], [.25,.75])
    x[:,145:] = -500
    e[:,145:] = 1
    other_ids, _, updated = cohort(x, e, 144)
    assert np.array_equal(other_ids,ids)
    assert all(np.array_equal(updated[k], d[k]) for k in d)


def test_training_and_target_windows_use_distinct_exact_boundaries():
    e=np.zeros((5,578))
    for i,t in enumerate([432,433,504,505,577]):
        e[i,t]=1
    assert history_labels(e, np.arange(5),432).tolist()==[0,1,1,0,0]
    assert horizon_labels(e, np.arange(5)).tolist()==[0,0,0,1,0]
    with pytest.raises(ValueError):
        history_labels(e,np.arange(5),504)


def test_prefix_reader_is_independent_of_all_future_values(tmp_path):
    def save(path, suffix):
        path.write_text(','.join(map(str,range(578)))+'\n' + ','.join(['0']*505+[suffix]*73)+'\n')
    a,b = tmp_path/'a.csv', tmp_path/'b.csv'
    save(a,'secret'); save(b,'0')
    assert np.array_equal(collect_prefix(a),collect_prefix(b))
    assert collect_prefix(a).shape==(1,505)


def test_local_probability_is_finite_and_penalty_chosen_using_only_historical_folds():
    hist=[]
    for i in range(5):
        x=np.array([[-2.],[-1.],[1.],[2.]])
        hist.append((x,np.array([0,0,1,1])))
    fits, probs=local_predictions(hist,np.array([[-.5],[.5]]))
    assert all(0<p<1 for p in probs) and probs[1]>probs[0]
    assert fits['penalty'] in [1,10,100] and set(fits['validation_brier'])=={'1','10','100'}


def test_saved_scores_cover_the_same_named_rows_and_match_frozen_predictions():
    import gzip
    import hashlib
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results"
    lock = root / "rpe_division_history_frozen.json.gz"
    frozen = json.loads(gzip.decompress(lock.read_bytes()))
    score = json.loads(gzip.decompress((root / "rpe_division_history_scores.json.gz").read_bytes()))
    assert hashlib.sha256(lock.read_bytes()).hexdigest() == score['frozen_sha256']
    assert len(frozen['row_ids']) == len(set(frozen['row_ids'])) == 215
    assert score['row_ids'] == frozen['row_ids'] and sum(score['labels']) == 26
    assert max(row['outcome_last_frame'] for row in frozen['coverage']) == 504
    truth = np.array(score['labels'])
    for method, raw in frozen['predictions'].items():
        p = np.array(raw)
        assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
        assert score['metrics'][method]['brier'] == pytest.approx(np.mean((truth-p)**2))


def test_scorer_rejects_corrupt_lock_before_opening_outcomes(tmp_path):
    from score_rpe_division_history import score
    frozen = tmp_path / "changed"
    frozen.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen prediction"):
        score(frozen, "0" * 64, tmp_path / "absent")
