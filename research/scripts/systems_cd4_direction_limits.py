"""918 supplement. Bounds permitting one shared or person-specific convex combination."""
from io import BytesIO
import gzip
import json
import numpy as np
from scripts import systems_cd4_direction as m


def low(anchor, g, q):
    # A convex quadratic over a triangle minimizes in the interior or on an edge.
    if np.linalg.eigvalsh(q)[0] < -1.e-12:
        raise ValueError('Invalid Gram matrix')
    vertices = np.array([[0.,0.],[1.,0.],[0.,1.]])
    options = list(vertices)
    for k,a in enumerate(vertices):
        d = vertices[k-1]-a
        c = d@q@d
        if c>0:
            t = np.clip(-(g+2*q@a)@d/(2*c),0.,1.)
            options.append(a+t*d)
    if np.linalg.det(q)>0:
        point = np.linalg.solve(q,-g/2)
        if point.min()>=0 and point.sum()<=1:
            options.append(point)
    def loss(x):
        return anchor+x@g+x@q@x
    x = min(options,key=loss)
    # The tangent plane at x supports every feasible point, including the optimum.
    gap = max(0.,-np.min((vertices-x)@(g+2*q@x)))
    if gap>1.e-12 or x.min()<-1.e-14 or x.sum()>1+1.e-14:
        raise ValueError('Uncertified minimum')
    return loss(x),gap


def run():
    doc = json.loads(gzip.decompress(m.checked('comparisons.json.gz',m.PIN)))
    names = doc['labels']
    report = {}
    for site in m.SITES:
        p = np.load(BytesIO(m.checked(site+'.npy',doc['files'][site])))
        a,b = [m.select(names,p,k) for k in ('joint','separate')]
        g,u,_ = m.curve(a)
        h,v,_ = m.curve(b)
        pair = 'network915/separate+network915/joint'
        distance = 2*(a[1]+b[1])-4*p[:,names.index(pair)]
        for w,prefix in [(.25,'25:'),(.75,'75:')]:
            predicted = w*b[1]+(1-w)*a[1]-w*(1-w)*distance
            np.testing.assert_allclose(predicted,p[:,names.index(prefix+pair)],atol=1.e-12,rtol=0.)
        cross = (u+v-distance)/2
        q = np.array([[u,cross],[cross,v]]).transpose(2,0,1)
        slope = np.column_stack([g,h])
        shared,gap = low(a[0].mean(),slope.mean(0),q.mean(0))
        individual,errors = np.array([low(*z) for z in zip(a[0],slope,q,strict=True)]).T
        if individual.mean()>shared+1.e-12:
            raise ValueError('Nesting failure')
        best = doc['sites'][site]['full']['rival']
        report[site] = dict(site_excess=shared-best,person_excess=individual.mean()-best,
                            max_tangent_gap=max(gap,errors.max()))
    with (m.DEST/'limits.json').open('x') as out:
        print(json.dumps(dict(post_hoc=True,previous=m.PIN,sites=report),indent=2,allow_nan=False),file=out)


if __name__=='__main__':
    run()
