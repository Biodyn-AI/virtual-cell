"""Post hoc. Bound absolute error for arbitrary signed combinations of new shifts.

For residual r=y−start, design X=[1,estimators−start] and pair-balanced mass w,
every u with |u|<=w and X.T u=0 gives |r−X b|.T w >= u.T r for every real b.
The solver only suggests a witness. Verify feasibility in exact rational arithmetic.
"""
from fractions import Fraction
import warnings
import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog, OptimizeWarning


def solve(matrix,target):
    """Solve the small pivot correction over exact rational numbers."""
    rows = [[*map(Fraction,row),Fraction(y)] for row,y in zip(matrix,target,strict=True)]
    for j in range(len(rows)):
        pivot = max(range(j,len(rows)),key=lambda i:abs(rows[i][j]))
        rows[j],rows[pivot] = rows[pivot],rows[j]
        rows[j] = [v/rows[j][j] for v in rows[j]]
        for k,r in enumerate(rows):
            if k!=j:
                rows[k] = [v-r[j]*b for v,b in zip(r,rows[j],strict=True)]
    return [r[-1] for r in rows]


def check(y,start,estimates,pairs):
    _,index,count = np.unique(pairs,return_inverse=True,return_counts=True)
    den = count[index]*len(count)
    weight = 1./den
    x = np.column_stack([np.ones(len(y)),estimates-start[:,None]])
    k = x.shape[1]
    # Avoid an implicit thread pool in the linear program. SciPy passes these
    # options through to HiGHS and warns that they are solver-specific.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        lp = linprog(start-y,A_eq=x.T,b_eq=np.zeros(k),bounds=np.c_[-weight,weight],
                     method='highs-ds',options={'threads':1,'parallel':False})
    assert lp.success
    pivot = qr(x.T,mode='economic',pivoting=True)[2][:k].tolist()
    # Use integer common scales for stored binary64 inputs and the witness.
    scale = 2**96
    def ints(values):
        out = []
        for v in values:
            a,b = float(v).as_integer_ratio()
            assert scale%b==0
            out.append(a*(scale//b))
        return out
    baseline = ints(start)
    def difference(values):
        return [v-b for v,b in zip(ints(values),baseline,strict=True)]
    columns = [[scale]*len(y)]+[difference(v) for v in estimates.T]
    r = difference(y)
    u = [round(v*scale) for v in lp.x]
    dot = lambda a,b:sum(c*d for c,d in zip(a,b,strict=True))
    matrix = [[z[i] for i in pivot] for z in columns]
    shift = solve(matrix,[-dot(z,u) for z in columns])
    for i,adj in zip(pivot,shift,strict=True):
        u[i] += adj
    assert all(dot(z,u)==0 for z in columns)
    # A single common divisor guarantees exact compliance even at active bounds.
    norm = max(scale,max(abs(z)*int(d) for z,d in zip(u,den,strict=True)))
    assert all(abs(z)*int(d)<=norm for z,d in zip(u,den,strict=True))
    lower = Fraction(dot(r,u),scale*norm)
    out = float(lower)
    if Fraction(out)>lower:
        out = float(np.nextafter(out,-np.inf))
    assert Fraction(out)<=lower
    return dict(dimensions=k,mae_lower=out,divisor=float(norm/scale),
                exact_stationarity=True,exact_weight_caps=True)


def upper(y,prior,pairs):
    """Round a specific earlier competitor's exact equal-pair error upward."""
    _,index,count = np.unique(pairs,return_inverse=True,return_counts=True)
    total = Fraction()
    for truth,methods,n in zip(y,prior,count[index],strict=True):
        forecast = sum(map(Fraction,methods))/len(methods)
        total += abs(Fraction(truth)-forecast)/int(n)
    total /= len(count)
    out = float(total)
    if Fraction(out)<total:
        out = float(np.nextafter(out,np.inf))
    assert Fraction(out)>=total
    return out
