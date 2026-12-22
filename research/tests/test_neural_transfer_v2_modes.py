from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_transfer_v2_modes import mode_parts,predict


def test_modes_are_invariant_to_joint_target_and_gene_permutations():
    rng=np.random.default_rng(921);p=rng.normal(size=(2,6,80));names=[f'G{i}' for i in range(80)]
    v=rng.normal(size=80);ti=rng.permutation(6);gi=rng.permutation(80)
    params=dict(rank=3,mode_weight=.6,historical_pilot=[.25,1.,.5])
    original=predict(p,names,v,params)
    perm=predict(p[:,ti][:,:,gi],[names[i] for i in gi],v[gi],params)
    np.testing.assert_allclose(perm,original[ti][:,gi],rtol=1e-11,atol=1e-11)


def test_rank_one_reproducible_response_survives_with_zero_shared_mean():
    v=np.arange(1.,91.);profile=np.outer([-1.,0.,1.],v)
    modes=mode_parts(np.stack([profile,profile]),[f'G{i}' for i in range(len(v))],[1])
    np.testing.assert_allclose(modes[1],profile,atol=1e-10)
    anti=mode_parts(np.stack([profile,-profile]),[f'G{i}' for i in range(len(v))],[1])
    assert not np.any(anti[1])


def test_frozen_pilot_does_not_open_held_group(tmp_path):
    import json
    from neural_transfer_v2_modes_score import lock_pilot,score
    rng=np.random.default_rng(22);targets=np.array(list('ABCDE'));genes=np.array([f'G{i}' for i in range(20)])
    true=rng.normal(size=(5,20));early=true+rng.normal(size=(2,5,20))*.1
    np.savez(tmp_path/'bank.npz',genes=genes,targets=targets[:3],variability=np.ones(20),pilot_parameters=[.25,1.,.5])
    np.savez(tmp_path/'early.npz',genes=genes,targets=targets,profiles=early)
    (tmp_path/'params.json').write_text(json.dumps(dict(rank=2,mode_weight=.5,historical_pilot=[.25,1.,.5])))
    (tmp_path/'coverage.json').write_text(json.dumps(dict(eligible=targets.tolist())))
    lock_pilot(tmp_path,tmp_path/'bank.npz',tmp_path/'params.json')
    assert (tmp_path/'pilot-seal.json').exists() and not (tmp_path/'late.npz').exists()
    np.savez(tmp_path/'late.npz',genes=genes,targets=targets,profiles=np.stack([true,true]))
    score(tmp_path,tmp_path/'scores.json')
    q=json.loads((tmp_path/'scores.json').read_text())
    assert q['full']['primary']=='cross_gene_modes' and 'matched_historical' in q and 'novel_interventions' not in q
