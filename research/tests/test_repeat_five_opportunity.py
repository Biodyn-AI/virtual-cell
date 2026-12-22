import unittest
import numpy as np
from scripts.repeat_five_opportunity import mid,project,moments,outer,blocks,choose,field_scores,scalars

class Exploration(unittest.TestCase):
    def test_ranks_projection(self):
        y=np.array([0,5,0,9])
        np.testing.assert_array_equal(mid(y),[.25,.625,.25,.875])
        a=np.array([[.9,.7],[.1,.3]])
        np.testing.assert_allclose(project(a),[[.75,.7],[.25,.3]])
        np.testing.assert_allclose(project(a)[::-1],project(a[::-1]))

    def test_fields(self):
        q=np.array([[.25,.75],[.75,.25]])
        p=np.stack([q,1-q,q])
        labels,loss=field_scores(p,q,['a','b','trial'])
        self.assertEqual(labels,['a','b','a+b','25:a+b','75:a+b','trial'])
        np.testing.assert_allclose(loss,np.tile([0,.25,.0625,.140625,.015625,0],(2,1)))

    def test_person_reference(self):
        x=np.ones((4,128,5))
        y=np.ones((4,128,6))
        estimates=np.ones((4,6,128,6))*.5
        target=np.ones_like(y)*.5
        self.assertTrue(np.all(scalars(x,y,estimates,target)==0.))
        x[0]*=2
        q=scalars(x,y,estimates,target)
        self.assertGreater(q[0,0],0.)
        np.testing.assert_allclose(q.mean(0),0.,atol=1.e-12)

    def test_weighting_and_holdout(self):
        rng=np.random.default_rng(42)
        panels={}
        for lab,n in [('A',3),('B',5),('C',2)]:
            p=[rng.random((2,9+i,6)) for i in range(n)]
            target=[rng.random((9+i,6)) for i in range(n)]
            g=moments(p,target)
            self.assertEqual(g.shape,(n,6,3,3))
            panels[lab]=blocks(g,rng.normal(size=(n,5)))
            if lab=='A':
                stack=np.column_stack([p[1][:,:,2].T,target[1][:,2]])-.5
                np.testing.assert_allclose(g[1,2],stack.T@stack/len(stack))
        expected=outer(panels,'A')
        panels['A']=np.nan
        for key,v in outer(panels,'A').items():
            np.testing.assert_array_equal(v,expected[key])

    def test_optimism(self):
        loss=np.array([[[0.,1.],[0.,1.]],[[1.,0.],[1.,0.]]])
        self.assertEqual(choose(loss,loss,'site'),.5)
        self.assertEqual(choose(loss,loss,'marker'),.5)
        self.assertEqual(choose(loss,loss,'person'),0.)
        self.assertEqual(choose(loss,1-loss,'both'),1.)
