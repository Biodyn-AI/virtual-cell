import numpy as np
import torch

from scripts import systems_division_population as p


def test_peers_exclude_target_and_other_images():
    features = torch.tensor([[2.],[3.],[-1.],[8.]])
    frame = torch.tensor([0,0,0,1])
    other = p.peers(features,frame,2)
    torch.testing.assert_close(other,torch.tensor([[1.],[.5],[2.5],[0.]]))


def test_order_and_unrelated_frames_cannot_change_predictions():
    torch.manual_seed(1994)
    net = p.Population()
    seq = torch.randn(6,16,7)
    static = torch.randn(6,16)
    frame = torch.tensor([0,0,1,1,0,1])
    idx = torch.tensor([4,0,1])
    with torch.no_grad():
        all_frames = net(seq,static,frame,2,'joint')
        just_one = net(seq[idx],static[idx],frame[idx],1,'joint')
        torch.testing.assert_close(all_frames[idx],just_one)
        short = net(seq,static,frame,2,'short')
        seq[:,0:12] += 5
        seq[:,-4,3] += 5
        torch.testing.assert_close(short,net(seq,static,frame,2,'short'))
        isolated = net(seq,static,frame,2,'alone')
        static[0] += 3
        torch.testing.assert_close(isolated[1],net(seq,static,frame,2,'alone')[1])


def test_all_half_hours_train_and_only_two_hour_issues_score():
    h = np.arange(2,70.5,.5)
    frame = np.array([3]*len(h))
    fit,held = p.groups(frame,h,36)
    np.testing.assert_equal(h[np.concatenate(fit)],np.arange(2,34.5,.5))
    np.testing.assert_equal(h[np.concatenate(held)],np.arange(36,48,2))
    assert h[np.concatenate(p.groups(frame,h,48)[1])].max()==70
