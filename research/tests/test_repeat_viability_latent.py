"""Brute checks on invented exposures only."""
import unittest
import numpy as np
from scipy.stats import norm
from scripts.repeat_viability_latent import LEVELS,CURVES,GAIN,probability,initial,evidence,learn,posterior,statistics,forecast


class Latent(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[[100.,97.,73.],[100.,95.,75.]],[[115.,108.,72.],[98.,90.,66.]]])
        self.scope=np.array([0,1])

    def test_tail_and_monotonicity(self):
        self.assertEqual(len(CURVES),680)
        self.assertTrue((np.diff(CURVES,axis=1)<=0.).all())
        self.assertEqual(len(LEVELS),15)
        self.assertEqual(len(GAIN),17)
        y=np.array([100.,90.,0.,100.])
        m=np.array([105.,94.,8.,105.])
        z=probability(y,m,np.array([True,True,True,False]))
        expected=np.zeros(4)
        for sd,w in [(5.5,.93),(16.5,.07)]:
            expected+=w*np.array([norm.sf(100.,105.,sd),norm.pdf(90.,94.,sd),
                                  norm.cdf(0.,8.,sd),norm.pdf(100.,105.,sd)])
        np.testing.assert_allclose(z,expected,rtol=1.e-12)
        with self.assertRaises(ValueError):evidence(self.x[:,0],self.scope,GAIN,True)

    def test_explicit_curve_pair_enumeration(self):
        priors=np.zeros(len(CURVES))
        kept=[2,10,35,450,679]
        priors[kept]=[.2,.1,.2,.3,.2]
        gain=np.array([.85,1.,1.15])
        p=np.array([[.35,.55,.10],[.3,.4,.3]])
        like=evidence(self.x,self.scope,gain,True)
        measures=posterior(like,self.scope,priors,p,gain)
        for row in range(2):
            mass,values=[],[]
            for s,g in enumerate(gain):
                for a in kept:
                    for b in kept:
                        mass.append(p[row,s]*priors[a]*priors[b]*like[row,0,s,a]*like[row,1,s,b])
                        u=g*CURVES[a,1]*CURVES[b,2]/100.
                        values.append([min(u,100.) if row==0 else u,u,u/g,float(u>=100.)])
            weights=mass/np.sum(mass)
            grid=np.array(values)
            m,u,l,h=weights@grid
            order=np.argsort(grid[:,0])
            q=grid[order[np.cumsum(weights[order]).searchsorted(.5)],0]
            sd=np.sqrt(weights@(grid[:,0]-m)**2)
            np.testing.assert_allclose(measures[row,1,2],[m,q,sd,u,l,h],atol=2.e-10,rtol=0.)
        points=np.array([[10.,20.,30.]])
        self.assertEqual(statistics(np.array([[.5,.25,.25]]),points.ravel())[0,1],10.)

    def test_updates_and_reversal(self):
        g,pi,p=initial('full')
        z=evidence(self.x,self.scope,g,True)
        a,b,steps=learn(z,self.scope,pi,p,16)
        np.testing.assert_allclose(a.sum(),1.)
        np.testing.assert_allclose(b.sum(1),1.)
        self.assertGreaterEqual(np.diff(steps).min(),-1.e-10)
        self.assertTrue(np.all(a>0.) and np.all(b>0.))
        for mode in ('full','exact','unit','fixed'):
            g,pi,p=initial(mode)
            forward=forecast(self.x,self.scope,g,pi,p,mode)
            reverse=forecast(self.x[:,::-1],self.scope,g,pi,p,mode)
            np.testing.assert_allclose(forward,reverse.transpose(0,2,1,3),rtol=0.,atol=1.e-8)
            mixed=forecast(self.x,np.full(2,.5),g,pi,p,mode)
            np.testing.assert_allclose(mixed,.5*(forecast(self.x,np.zeros(2),g,pi,p,mode)+
                                     forecast(self.x,np.ones(2),g,pi,p,mode)),rtol=0.,atol=1.e-8)


if __name__=='__main__':unittest.main()
