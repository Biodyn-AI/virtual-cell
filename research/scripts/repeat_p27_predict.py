"""Issue equal-input p27 forecasts on a single study's disjoint calibration/evaluation cells."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import SplineTransformer
from repeat_p21_lang_projection import native_projection

NOMINEE = 'intact_blend'


def quadratic(x):
    z = x - .5
    return np.column_stack((z, z*z, z[:,0]*z[:,1], z[:,0]*z[:,2], z[:,1]*z[:,2]))


def design(x, well, levels):
    return np.column_stack([x, well[:, None] == levels]) if len(levels) else x


def corrected(x, y, q, train_well, query_well, prior, query_prior):
    pooled = Ridge(4.).fit(quadratic(x), y - prior)
    residual = y - prior - pooled.predict(quadratic(x))
    shared = query_prior + pooled.predict(quadratic(q))
    both, local = shared.copy(), query_prior.copy()
    for well in np.unique(query_well):
        t, h = train_well == well, query_well == well
        both[h] += Ridge(8.).fit(x[t] - .5, residual[t]).predict(q[h] - .5)
        local[h] += Ridge(8.).fit(x[t] - .5, y[t] - prior[t]).predict(q[h] - .5)
    return dict(raw=query_prior.copy(), pooled=shared, local=local, both=both)


def direct(x, y, q, train_well, query_well, levels):
    # Well indicators identify genuine local calibration contexts for all pooled fits.
    train = design(x, train_well, levels)
    held = design(q, query_well, levels)
    square = design(quadratic(x), train_well, levels)
    qsquare = design(quadratic(q), query_well, levels)
    bank = {}
    for alpha in (.25, 4., 16.):
        for label, inputs, queries in [('ridge',train,held),('quadratic',square,qsquare)]:
            bank[f'{label}_{alpha:g}'] = Ridge(alpha).fit(inputs,y).predict(queries)
    for alpha in (.25,4.):
        spl = SplineTransformer(n_knots=4,degree=2,include_bias=False).fit(x)
        sx = design(spl.transform(x),train_well,levels)
        sq = design(spl.transform(q),query_well,levels)
        bank[f'spline_{alpha:g}'] = Ridge(alpha).fit(sx,y).predict(sq)
    for gamma in (1.,8.):
        bank[f'kernel_{gamma:g}'] = KernelRidge(alpha=1.,kernel='rbf',gamma=gamma).fit(train,y).predict(held)
    for k in (3,12):
        bank[f'neighbors_{k}'] = KNeighborsRegressor(k,weights='distance').fit(train,y).predict(held)
    models = {
        'extra':ExtraTreesRegressor(n_estimators=128,max_features=1.,min_samples_leaf=4,random_state=99,n_jobs=1),
        'extra_fine':ExtraTreesRegressor(n_estimators=128,max_features=1.,min_samples_leaf=2,random_state=99,n_jobs=1),
        'forest':RandomForestRegressor(n_estimators=128,max_features=1.,min_samples_leaf=4,random_state=99,n_jobs=1),
        'huber':HuberRegressor(alpha=1.,max_iter=500),
        'boost':GradientBoostingRegressor(n_estimators=80,max_depth=2,min_samples_leaf=4,learning_rate=.04,random_state=99),
        'histogram_boost':HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=7,min_samples_leaf=5,l2_regularization=2.,random_state=99),
    }
    for name,model in models.items():
        bank[name] = model.fit(train,y).predict(held)
    return bank


def estimate(x, y, q, train_well, query_well, profiles, durations):
    levels = np.unique(train_well)
    if set(levels) != set(query_well) or not np.isfinite(np.r_[x.ravel(),y,q.ravel()]).all():
        raise ValueError('Missing registered calibration or input')
    pool = direct(x,y,q,train_well,query_well,levels)
    local = {name:np.zeros(len(q)) for name in pool}
    for well in levels:
        t,h = train_well == well, query_well == well
        sub = direct(x[t],y[t],q[h],train_well[t],query_well[h],[])
        for name,values in sub.items():
            local[name][h] = values
    bank = {'constant':np.full(len(q),.5)}
    for index,name in enumerate(('prb','dna','area')):
        bank[name] = q[:,index].copy()
        bank['inverse_'+name] = 1.-q[:,index]
    for name in pool:
        bank['pooled_'+name] = pool[name]
        bank['local_'+name] = local[name]
        bank[name+'_average'] = .5*(pool[name]+local[name])
    all_features = np.vstack([x,q])
    for tag in ('intact','disabled','empirical','flat'):
        if tag == 'flat':
            signal = np.full(len(all_features), .5)
        else:
            signal = native_projection(all_features,profiles[tag+'_prb'],profiles[tag+'_p27'],True,durations)
        core = corrected(x,y,q,train_well,query_well,signal[:len(x)],signal[len(x):])
        bank[tag+'_corrected'] = core['both']
        bank[tag+'_blend'] = .5*(core['both']+bank['extra_average'])
        for stage in ('raw','pooled','local'):
            bank[tag+'_'+stage] = core[stage]
            bank[tag+'_'+stage+'_blend'] = .5*(core[stage]+bank['extra_average'])
    return bank
