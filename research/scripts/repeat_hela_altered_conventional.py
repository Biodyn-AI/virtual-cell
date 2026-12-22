"""Issue the fixed physical and tabular comparisons, including calibration-fold predictions."""
import io
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def tree_forecasts(x, y, query):
    guard = dict(random_state=53)
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "extra_trees": ExtraTreesRegressor(n_estimators=96, min_samples_leaf=4, n_jobs=1, **guard),
        "hist_absolute_error": HistGradientBoostingRegressor(loss="absolute_error", max_iter=160,
            max_leaf_nodes=15,min_samples_leaf=12,early_stopping=False,**guard)}
    forecasts = {name:model.fit(x,y).predict(query) for name,model in models.items()}
    forecasts["blend"]=(forecasts["extra_trees"]+forecasts["hist_absolute_error"])/2
    return forecasts


def issue(packet):
    p=packet
    query_fields={name:values.copy() for name,values in zip(p["physical_names"].tolist(),p["query_physics"].T,strict=True)}
    oof={}
    for group in ("pooled","Basel","Wang"):
        local=group!="pooled"
        tr=(p["train_sites"]==group) if local else np.ones(len(p["train_ids"]),bool)
        q=(p["query_sites"]==group) if local else np.ones(len(p["query_ids"]),bool)
        for fold in ([-1,0,1,2,3] if local else [-1]):
            on_query=fold==-1
            targets=query_fields if on_query else oof
            source="query" if on_query else "train"
            use=q if on_query else tr & (p["train_fold"]==fold)
            train=tr if on_query else tr & (p["train_fold"]!=fold)
            role="site" if local else "pooled"
            def add(name,values):
                bank=targets.setdefault(name,np.full(len(use),np.nan))
                bank[use]=np.clip(values,0.,1.)
            y=p["train_y"][train]
            for mode in ("direct","residual"):
                residual=mode=="residual"
                forecasts=tree_forecasts(p["train_X"][train],y-(p["train_anchor"][train] if residual else 0.),
                                         p[source+"_X"][use])
                for name,v in forecasts.items():
                    add("/".join((role,mode,name)),v+(p[source+"_anchor"][use] if residual else 0.))
            if local:
                # The parental endpoint fallback is itself a prior-only forecast.
                parent_col=p["physical_names"].tolist().index("unchanged_parent")
                parental=p["train_physics"][train,parent_col]
                parent=p[source+"_physics"][use,parent_col]
                add("site/parent",parent)
                add("site/shifted_parent",parent+np.median(y-parental))
                add("site/parent_ridge",make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(parental[:,None],y).predict(parent[:,None]))
                add("site/median",np.full(use.sum(),np.median(y)))
                add("site/kinetic_transfer",p[source+"_anchor"][use])
                if on_query:
                    historical=p["historical_sites"]==group
                    transfer=tree_forecasts(p["historical_X"][historical],p["historical_y"][historical],p["query_earlier"][q])
                    for name,v in transfer.items():add("site/parent_trained/"+name,v)
    arrays={}
    for suffix,banks in (("query",query_fields),("fold",oof)):
        keys=sorted(banks)
        values=np.column_stack([banks[k] for k in keys])
        if not np.isfinite(values).all():raise ValueError("Incomplete conventional forecast bank")
        arrays[suffix+"_names"]=keys
        arrays[suffix+"_values"]=values
    return dict(arrays,ids=p["query_ids"],train_ids=p["train_ids"],folds=p["train_fold"])


if __name__=="__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as archive:
        forecasts=issue(dict(archive))
    dest=io.BytesIO()
    np.savez_compressed(dest,**forecasts)
    sys.stdout.buffer.write(dest.getvalue())
