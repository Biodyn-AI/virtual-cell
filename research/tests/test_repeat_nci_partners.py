import numpy as np
import pandas as pd
import pytest

from scripts.repeat_nci_partners import ARMS, features, history_blocks, select


def frames():
    rows = []
    def add(pair, lines, growth, da=1., db=1.):
        for line,value in zip(lines,growth,strict=True):
            i = len(rows)
            rows.append(dict(line=line,center=i,experiment='e',plate=i,first=pair[0],
                             second=pair[1],pair='/'.join(pair),dose_a=da,dose_b=db,
                             a0=95.,a1=90.,a2=60.,b0=90.,b1=80.,b2=60.,
                             lot_a='lot',lot_b='other',response=float(value)))
    add('AC','xyz',[45,55,65])
    add('BD','xyz',[35,65,50])
    add('AB','xy',[20,40])
    add('AB','xy',[70,-70],db=2.)
    add('AC','xyz',[-70,10,5],da=3.)
    add('CD','xyz',[0,0,50])
    add('AB','z',[999])
    frame = pd.DataFrame(rows)
    return frame.iloc[:-1].copy(), frame.iloc[-1:].drop(columns='response').copy()


def test_explicit_one_partner_kernel_and_equal_dose_filter():
    h,q = frames()
    x = features(h,q)
    assert x.shape==(1,3,13)
    # Both single readings are constant in the historical grids, so the two
    # departure profiles coincide. One observed partner shrinks by 1/6.
    np.testing.assert_allclose(x[0,0,:10],[10/6,10/6,10/6,10/6,1,0,0,0,0,1])
    gram = np.zeros((3,3))
    for raw in [[-10.,0.,10.],[-15.,15.,0.]]:
        u = np.asarray(raw)/np.sqrt(np.mean(np.square(raw)))
        v = u/np.sqrt(4+u*u)
        gram += np.outer(v,v)/2
    pred = gram[:,:2]@np.linalg.solve(gram[:2,:2]+np.eye(2),[-10.,10.])
    np.testing.assert_allclose(x[0,0,10:],[pred[2],pred[2],gram[2,2]])
    np.testing.assert_allclose(x[0,1,10:],[pred[0],pred[0],gram[0,0]])
    # Keep the original query out of the peer system after relabeling.
    shifted = np.roll(np.roll(gram,-1,axis=0),-1,axis=1)
    control = shifted[2,:2]@np.linalg.solve(shifted[:2,:2]+np.eye(2),[-10.,10.])
    np.testing.assert_allclose(x[0,2,10:],[control,control,shifted[2,2]])
    assert not np.isclose(control,pred[0])
    h.loc[h.dose_b==2.,'response'] += 500
    h.loc[h.dose_a==3.,'response'] -= 500
    h.loc[h.pair=='C/D','response'] += 500
    np.testing.assert_array_equal(features(h,q),x)


def test_orientation_and_order_do_not_matter():
    h,q = frames()
    def reverse(z):
        mapping = [('first','second'),('lot_a','lot_b'),('dose_a','dose_b')]
        mapping.extend(('a'+str(i),'b'+str(i)) for i in range(3))
        return z.rename(columns={k:v for a,b in mapping for k,v in ((a,b),(b,a))})
    np.testing.assert_allclose(features(h,q),features(reverse(h.iloc[::-1]),reverse(q)))
    q['a1'] = q.b1
    x = features(h,q)
    np.testing.assert_allclose(x[:,:,:5],x[:,:,5:10])


def test_missing_support_keeps_row_and_does_not_invent_strength():
    h,q = frames()
    np.testing.assert_array_equal(features(h[h.pair=='C/D'],q),np.zeros((1,3,13)))
    x = features(h[h.pair!='A/B'],q)
    assert x[0,0,12]>0 and not x[0,0,10:12].any()
    assert x[0,0,4]==1 and x[0,0,9]==1


def test_repeated_values_collapsed_before_centering_and_omissions_are_zero():
    x = np.array([[-100.,np.nan,20.],[0.,np.nan,np.nan],[300.,np.nan,20.]])
    summaries,k = history_blocks(np.stack((x,x),axis=-1))
    np.testing.assert_allclose(summaries[:,4],[2,1,2])
    np.testing.assert_allclose(summaries[:,0],[-60/7,0.,60/7])
    assert np.isfinite(k).all()
    assert np.linalg.eigvalsh(k).min()>-1.e-12
    h,q = frames()
    repeated = pd.concat([h,h.assign(center=h.center+100,plate=h.plate+100)])
    np.testing.assert_allclose(features(h,q),features(repeated,q))


def test_guards_and_control_columns():
    h,q = frames()
    for bad in [q.assign(response=0.),q.assign(line='x'),q.assign(plate=1)]:
        with pytest.raises(ValueError):
            features(h,bad)
    v = features(h,q)
    none,own,kernel,rotated,aligned,full = [select(v,k) for k in ARMS]
    np.testing.assert_array_equal(own+kernel,full)
    np.testing.assert_array_equal(rotated,v[:,1])
    np.testing.assert_array_equal(aligned,v[:,2])
    np.testing.assert_array_equal(aligned[:,:10],rotated[:,:10])
    assert not none.any() and not own[:,10:].any() and not kernel[:,:10].any()
    with pytest.raises(ValueError):
        select(v,'extra')
