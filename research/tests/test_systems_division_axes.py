import numpy as np
from scripts import systems_division_axes as m


def test_rectangle_forward_projection_and_rotation():
    theta = np.array([0.,np.pi/2,np.pi/4,0.])
    s = np.log([3,3,3,1])
    raw = np.column_stack((np.zeros((4,2)),np.pi*np.array([3,3,3,1]),s,s*np.cos(2*theta)))
    side = m.sides(raw,False)
    np.testing.assert_allclose(side,[[6,2],[2,6],[np.sqrt(20)]*2,[2,2]])
    recovered = raw.copy()
    recovered[:,2] = side.prod(1)
    recovered[:,4] = np.log(side[:,0]/side[:,1])
    np.testing.assert_allclose(m.sides(recovered,True),side)


def test_coincident_equal_opposite_change_and_conserved_length():
    size = np.ones((2,2))
    diff = np.array([[.4,.4],[-.4,-.4]])
    exchange,own = m.effects(size,diff,np.zeros_like(size),'joint')
    np.testing.assert_allclose(own,diff/3)
    np.testing.assert_allclose(exchange,2*diff/3)
    size[1] = [3.,2.]
    exchange,own = m.effects(size,diff,np.array([[1.,0.],[0.,0.]]),'joint')
    np.testing.assert_allclose(exchange[:,1],0.,atol=1.e-14)
    np.testing.assert_allclose((exchange*size).sum(0),0.,atol=1.e-14)
    np.testing.assert_allclose((exchange+own)*size,diff)


def test_rigid_axis_swap_and_scale_do_not_change_evidence():
    rng = np.random.default_rng(1021)
    size = rng.uniform(.5,2.,(4,2))
    pos = rng.normal(size=(4,2))
    diff = rng.normal(size=(4,2))*.3
    for mode in ('joint','isotropic','perpendicular','direct'):
        z = m.effects(size,diff,pos,mode)
        other = m.effects(5*size[:,::-1],5*diff[:,::-1],5*pos[:,::-1]+4,mode)
        np.testing.assert_allclose(m.marks(*z),m.marks(*other),atol=1.e-12)
    a = np.array([[-.1,-.2],[.4,.2],[-.1,.1],[0.,.1]])
    np.testing.assert_allclose(m.marks(a,a)[:,2],[-1.,2.,0.,0.])
