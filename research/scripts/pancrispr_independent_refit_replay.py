"""Refit a deterministic subset separately from the remote worker to verify portable forecasts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor


def replay(folder,limit=32):
    training=folder/'refit_author_query.npz';panel=folder/'refit_final_panel.npz'
    with np.load(training) as t,np.load(panel) as saved,np.load(folder/'refit_corrected.npz') as run:
        np.testing.assert_array_equal(t['ids'],saved['ids']);np.testing.assert_array_equal(t['variants'],saved['variants'])
        index={str(k):i for i,k in enumerate(t['genes'])};actual=saved['predictions']
        order=sorted(range(len(saved['genes'])),key=lambda i:hashlib.sha256(('split-replay:'+saved['genes'][i]).encode()).hexdigest())[:limit]
        tree_counts=t['tree_counts'];features=t['features'];X=t['train'];responses=t['y'];query=t['query'];genes=saved['genes'];errors={}
        for i in order:
            gene=genes[i];j=index[gene];selection=features[j][features[j]!=-1];y=responses[:,j];known=np.isfinite(y)
            rng=int(hashlib.sha256(('pancrispr-goloco-refit-v1:'+gene).encode()).hexdigest()[:8],16)
            estimator=RandomForestRegressor(n_estimators=int(tree_counts[j]),bootstrap=True,criterion='squared_error',min_samples_leaf=5,
                         min_samples_split=2,max_features='log2',max_depth=7,n_jobs=1,random_state=rng)
            estimator.fit(X[:,selection][known,:],y[known])
            errors[gene]=float(np.max(np.abs(estimator.predict(query[:,selection]).astype('f4')-actual[:,i])))
        report=dict(version=sklearn.__version__,worker_version=str(run['sklearn_version']),genes=errors,rows=len(actual),
                    max_disagreement=max(errors.values()),exactly_reproduced=sum(v==0 for v in errors.values()))
        (folder/'refit_final_portable_check.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='genes'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);args=p.parse_args();replay(args.folder)
