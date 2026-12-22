"""Evaluate the explicitly supported legacy sklearn forest format without importing old estimators."""
import io
import pickle
import numpy as np
from numba import njit


class ArchivedEstimator:
    """Store the state of old scikit-learn estimators without importing executable model code."""
    def __init__(self,*args):pass


class ForestReader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name) in {('sklearn.ensemble._forest','RandomForestRegressor'),('sklearn.tree._classes','DecisionTreeRegressor'),('sklearn.tree._tree','Tree'),('numpy.random._pickle','__randomstate_ctor')}:
            return ArchivedEstimator
        safe={('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,
            ('numpy.core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,
            ('numpy.core.multiarray','scalar'):np.core.multiarray.scalar}
        if (module,name) not in safe:raise ValueError(f'Unsupported archived object {module}.{name}')
        return safe[module,name]


@njit(cache=True)
def forest_predictions(x,left,right,features,thresholds,values,roots):
    output=np.zeros(len(x))
    for i in range(len(x)):
        total=0.
        for root in roots:
            node=root
            while left[node]>=0:
                node=left[node] if x[i,features[node]]<=thresholds[node] else right[node]
            total+=values[node]
        output[i]=total/len(roots)
    return output


def predict_one(raw,query):
    forest=ForestReader(io.BytesIO(raw)).load()
    if forest._sklearn_version!='0.22.1' or query.shape[1]!=forest.n_features_:raise ValueError('Different forest format or axis')
    trees=[t.tree_ for t in forest.estimators_];roots=np.cumsum([0]+[len(t.nodes) for t in trees[:-1]])
    nodes=np.concatenate([t.nodes for t in trees]);off=np.repeat(roots,[len(t.nodes) for t in trees]);left=nodes['left_child'];right=nodes['right_child']
    return forest_predictions(np.ascontiguousarray(query,dtype='f4'),np.where(left<0,-1,left+off),np.where(right<0,-1,right+off),
                              nodes['feature'].copy(),nodes['threshold'].copy(),np.concatenate([t.values.ravel() for t in trees]),roots)
