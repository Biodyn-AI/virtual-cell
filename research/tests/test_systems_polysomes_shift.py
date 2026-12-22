import gzip
from io import BytesIO
import tarfile

import numpy as np

from scripts import systems_polysomes_shift as study


def test_only_independent_pretreatment_arrays_are_opened(tmp_path):
    archive = tmp_path/"assay.tar"
    runs = np.arange(18).astype(str).reshape(3,2,3)
    with tarfile.open(archive, "w") as stream:
        for i in [0,1,2,6,7,8]:
            content = ("FEATURES\tFeatureNum\tProbeName\tControlType\tgProcessedSignal\tgIsWellAboveBG\n"
                       "DATA\t1\tA\t0\t1\t0\nDATA\t2\tA\t0\t4\t1\n"
                       "DATA\t3\tB\t0\t8\t1\nDATA\t4\tC\t0\t16\t1\n")
            body = gzip.compress(content.encode())
            header = tarfile.TarInfo(f"{i}.txt.gz")
            header.size = len(body)
            stream.addfile(header,BytesIO(body))
    log, detected, counts = study.pretreatment(archive,runs,{"A":0,"B":0,"C":1},2)
    assert log.shape == detected.shape == (2,3,2)
    np.testing.assert_array_equal(counts,[2,1])
    np.testing.assert_allclose(log[:,:,0],-.5)
    np.testing.assert_allclose(detected[:,:,0],.75)


def test_disjoint_and_shared_arrays_have_identical_response_and_feature_marginals():
    rng = np.random.default_rng(99)
    log = rng.normal(size=(2,3,7))
    levels = rng.normal(size=(2,2,3,7))
    args = (log,log>0,np.ones(7),levels)
    a,changes = study.rotations(*args,coupled=False)
    b,second = study.rotations(*args,coupled=True)
    np.testing.assert_equal(changes,second)
    np.testing.assert_allclose(changes.mean(1),(levels[:,1]-levels[:,0]).mean(1).T)
    np.testing.assert_array_equal(np.sort(a,axis=1),np.sort(b,axis=1))
    for k in range(9):
        for arm,index in enumerate(divmod(k,3)):
            np.testing.assert_equal(a[:,k,arm],log[arm,index])
            np.testing.assert_equal(b[:,k,arm],log[arm,(index+1)%3])
            baseline = np.delete(levels[arm,0],index,axis=0).mean(0)
            np.testing.assert_allclose(changes[:,k,arm],levels[arm,1].mean(0)-baseline)


def test_fold_ignores_all_held_responses_and_controls_use_training_center():
    rng = np.random.default_rng(27)
    n = 200
    x = rng.normal(size=(n,9,6))
    bio = rng.normal(size=(n,5))
    bio[:,0] = np.arange(n)%2
    bio[:,1] = 0.
    y = rng.normal(size=(n,9))
    train = np.arange(n)<160
    fitted = study.fold(x,bio,bio,y,train)
    median = np.median(y[train])
    np.testing.assert_allclose(fitted["rtm50"],median+.5*(x[~train,:,2]-np.median(x[train,:,2])))
    np.testing.assert_equal(fitted["joint"],fitted["shuffled"])
    y[~train] = np.nan
    altered = study.fold(x,bio,bio,y,train)
    assert len(altered)==len(fitted)==12 and list(altered)[0]=="joint"
    for label,estimate in altered.items():
        assert estimate.shape==(40,9)
        np.testing.assert_equal(estimate,fitted[label])


def test_shuffle_is_joint_within_chromosome_and_support():
    chromosome = np.repeat(["1","2"],90)
    bio = np.column_stack((np.tile([0,1,1],60),np.tile([0,0,1],60),np.arange(180),-np.arange(180)))
    shuffled = study.shuffle(bio,chromosome)
    np.testing.assert_equal(shuffled[:,:2],bio[:,:2])
    np.testing.assert_equal(shuffled[:,2],-shuffled[:,3])
    np.testing.assert_equal(chromosome[shuffled[:,2]],chromosome)
    assert not np.array_equal(shuffled,bio)


def test_overlap_shift_omits_nonshared_cells_and_recomputes_weights():
    # 2 chromosomes by 2 strata by 2 support groups. Count, total sum, poly sum.
    table=np.array([[[[2,0,2],[2,2,6]], [[1,0,1],[0,0,0]]],
                    [[[2,0,2],[2,2,6]], [[0,0,0],[1,1,8]]]],float)
    raw,balanced = study.support_gap(table,np.array([[1.,1.],[1.,0.],[2.,0.]]))
    np.testing.assert_allclose(raw[0],[1.,3.,2.])
    np.testing.assert_allclose(balanced[0],[1.,(2*2+.5*7)/2.5,2.])
    np.testing.assert_allclose(balanced[1:],[ [1.,2.,1.], [1.,2.,1.] ])


def test_split_loss_does_not_cancel_between_repeated_measurements():
    targets = np.array([[1.,-1.],[2.,-2.]])
    forecasts = np.array([[[0.,0.],[0.,0.]], [[1.,1.],[1.,1.]]])
    totals,counts,per_split = study.losses(targets,forecasts,np.array(["x","y"]),["x","y"],
                                         [(0,0,1.),(1,1,1.),(0,1,.25)])
    np.testing.assert_array_equal(counts,[1,1])
    np.testing.assert_allclose(totals,[[1.,1.,1.],[2.,2.,2.]])
    np.testing.assert_allclose(per_split[:,1],[.5,2.5])
