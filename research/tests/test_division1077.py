import numpy as np
from scripts import division1077 as m


def test_signed_features_score_changes_and_alignment():
    x = np.zeros((2,30))
    x[:,m.COLS] = np.arange(14)
    np.testing.assert_array_equal(x[0,m.COLS],np.arange(14))
    a = m.rank(x[:,m.COLS],2)
    np.testing.assert_array_equal(a,0.)
    # Query rows cannot change the pilot distribution.
    p = np.arange(10.).reshape(-1,1)
    np.testing.assert_array_equal(m.rank(p,4)[:6],m.rank(p[:6],4))
    assert m.rank(p,4)[0]<0 and m.rank(p,4)[-1]>0


def test_alfi_trajectories_do_not_join_parent_ids_or_cross_gaps():
    # Keep decimal IDs as literal strings, including 1.1 and 1.10.
    rows = []
    for name in ('1.1','1.10'):
        for i in range(1,19):
            if name=='1.10' and i==5:
                continue
            rows.append(dict(ImNo=i,ID=name,xmin=i,ymin=0,width=4,height=4,
                             Parent='1',Class='Mitosis' if i==17 else 'Interphase'))
    x,y,audit = m.boxes(rows)
    assert audit['tracks']==2 and audit['gaps']==1 and audit['eligible']==2
    np.testing.assert_array_equal(y,[1,0])
    np.testing.assert_allclose(x[:,[8,9,10,13]],[[1,1,4,1]]*2)
    np.testing.assert_allclose(x[:,:8],0.)


def test_masked_input_and_within_frame_null():
    x=np.arange(80.).reshape(5,-1)
    field=np.array([0,0,1,1,1])
    hour=np.array([1,1,1,1,2])
    z=m.shuffle_motion(x,field,hour)
    np.testing.assert_array_equal(z[:,:8],x[:,:8])
    np.testing.assert_array_equal(z[:,8:11],x[[1,0,3,2,4],8:11])
    np.testing.assert_array_equal(z[:,11:13],x[:,11:13])


def test_shared_offset_and_correction_output():
    torch = m.torch
    torch.manual_seed(110)
    net = m.State()
    x = torch.linspace(-1,1,7*14).reshape(7,14)
    p = torch.ones(7)*.4
    a = net.delta(x,p).detach().numpy()
    z = net.features(x).detach().numpy()
    w = net.split.weight.detach().numpy()[0]
    expected = z@(w[:24]+.4*w[24:])+net.split.bias.detach().numpy()[0]
    np.testing.assert_allclose(a,expected,rtol=0.,atol=2.e-7)


def test_other_lab_excludes_both_magnifications():
    assert m.training_panels('Clemson10')==['Granada']
    assert m.training_panels('Clemson20')==['Granada']
    assert m.training_panels('Granada')==['Clemson20','Clemson10']


def test_duplicate_ids_break_history():
    rows = [dict(ImNo=i,ID='10.1',xmin=i,ymin=0,width=4,height=4,
                 Parent='0',Class='Interphase') for i in range(1,21)]
    x,y,audit=m.boxes(rows+[rows[1]])
    assert len(x)==len(y)==2 and audit['ambiguous']==1
