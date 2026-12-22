"""Contract checks for an independent audit of received 1084 predictions."""
import numpy as np
import pytest
from scripts import transfer1084_review as audit


def test_exact_match_and_reordered_channels():
    names=['Samples','Class']+[f'{k}-13C{i:02}' for k,n in [('lactate',4),('Malate',5),('citrate',7)] for i in range(n)]
    row=['a','g']+list(range(1,17))
    order=[0,1]+list(range(17,1,-1))
    header=[names[i] for i in order]
    packet=[row[i] for i in order]
    x=audit.read(header,[packet],{'a':'g'})
    np.testing.assert_array_equal(x,[np.arange(1,17)])
    for h,rows in [(header,[packet,packet]),(header,[row[:1]+['new']+row[2:]]),
                   (header+header[-1:],[packet+[0]]),(header,[])]:
        with pytest.raises(ValueError):
            audit.read(h,rows,{'a':'g'})


def test_decode_and_blindness():
    x=np.arange(1.,81.).reshape(5,16)
    x[1,2]=-1
    x[2,12]=np.nan
    x[3,5:9]=0
    x[4,10:]=0
    keep,q,y=audit.decode(x)
    np.testing.assert_equal(keep,[True,False,False,False,False])
    assert q.shape==(1,10) and y.shape==(1,6)
    assert q[0,-1]==pytest.approx(81/91)
    x[0,10:]=x[0,10:][::-1]
    _,rotated,target=audit.decode(x)
    np.testing.assert_allclose(q,rotated)
    assert not np.array_equal(target,y)


def test_combining_chemistry_preserves_mass_and_is_known_for_one_labeled_carbon():
    # Labeled lactate carbon survives with probability 2/3. Malate is half labeled.
    # The unscaled product therefore has masses (1/6, 1/2, 1/3).
    q=np.array([[0,1,0,0,.5,.5,0,0,0,5/6],[0,1,0,0,.5,.5,0,0,0,.1]])
    plain,constrained,scale=audit.chem(q)
    np.testing.assert_allclose(plain[0],[.5,1/3,0,0,0,0])
    np.testing.assert_allclose(constrained[0],plain[0])
    np.testing.assert_allclose(constrained.sum(1),q[:,-1])
    assert scale[0]==pytest.approx(1) and 0<scale[1]<1


def test_balancing_reselection_and_omissions():
    values=np.array([[1.,2.,3.],[1.,2.,3.],[5.,0.,2.]])
    conditions=np.array(['a','a','b'])
    point,drops=audit.balance(values,conditions)
    np.testing.assert_allclose(point,[3.,1.,2.5])
    np.testing.assert_allclose(drops['a'],values[-1])
    np.testing.assert_allclose(drops['b'],values[0])
    labels=['hybrid1084','a','b']
    assert audit.report(labels,point)['best']=='a'
    assert audit.report(labels,np.array([0.,3.,1.]))['best']=='b'


def test_mixing_before_absolute_error():
    forecasts={name:np.zeros((1,6)) for name in audit.NAMES}
    for val in forecasts.values():
        val[0,0]=.5
    forecasts['mean'][0,:2]=[0.,.5]
    y=np.array([[.25,.25,0,0,0,0]])
    labels,loss=audit.losses(forecasts,y)
    assert len(labels)==118 and loss.shape==(1,118)
    assert loss[0,labels.index('uniform-0.5-mean')]==0
    assert loss[0,labels.index('uniform')]==.25
    forecasts['plain'][0,1]=.1
    with pytest.raises(ValueError):
        audit.losses(forecasts,y)


def test_ignore_missing_values_outside_the_registered_roster():
    h=['Samples','Class']+[f'{k} C13-label-{i}' if i else f'{k} C12 PARENT'
        for k,n in [('lactate',4),('Malate',5),('citrate',7)] for i in range(n)]
    rows=[['a','A']+[1]*16,['b','B']+['NA']*16]
    assert audit.read(h,rows,{'b':'B','a':'A'},use=[False,True]).shape==(1,16)


def test_omitting_a_condition_keeps_every_study_weight_fixed():
    samples={'s1':(np.array([.2]),{'c':np.array([.8])}),
             's2':(np.array([.3]),{'d':np.array([.4])})}
    full,low,high=list(audit.cases(samples))
    assert full[:2]==('','') and full[2][0]==pytest.approx(.25)
    assert low[:2]==('s1','c') and low[2][0]==pytest.approx(.55)
    assert high[:2]==('s2','d') and high[2][0]==pytest.approx(.3)


def test_passing_requires_one_percent_and_every_omission_positive():
    assert audit.passing([dict(vs_best=np.float64(.01)),dict(vs_best=.001)]) is True
    assert audit.passing([dict(vs_best=.01),dict(vs_best=0.)]) is False
    assert audit.passing([dict(vs_best=np.float64(.0099)),dict(vs_best=.001)]) is False
