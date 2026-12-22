"""Measure phase correction on the already-disclosed training assay without touching receiving p21."""
import io
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def source_validation(folder,adapter):
    source=folder.parent/'p21_external_transfer_88/harvard_packet.npz'
    archive=folder.parent/'cross_sectional_87/native.npz'
    if not (folder/'issue_restore.json').is_file():raise ValueError('Phase design must be irrevocably issued first')
    source_meta=json.loads((folder/'phase_sources.json').read_text())
    with np.load(source) as s,np.load(archive) as c:
        data=io.BytesIO();np.savez_compressed(data,x=s['x'],y=s['y'],ids=s['train_ids'],**dict(c),
            rpe=source_meta['records']['RPE']['balanced_occupancy'],u2os=source_meta['records']['U2OS']['balanced_occupancy'])
    path=Path(__file__).with_name('repeat_p21_phase_occupancy.py')
    old=Path(__file__).with_name('repeat_p21_external_model.py').read_text().split('def native_prior(',1)[1].split('\ndef convex_weights(',1)[0]
    code=path.read_text()+'\nfrom scipy.stats import rankdata,spearmanr\nfrom sklearn.ensemble import ExtraTreesRegressor\n'+'def native_prior('+old+'''
import io,sys,json
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:
    x,y,ids=b['x'],b['y'],b['ids'];modes=('intact','clearance_disabled','p53_disabled');curves={k:b[k] for k in modes}
    p={'uniform':None,'rpe':b['rpe'],'u2os':b['u2os']}
learned={}
for mode,states in curves.items():
    learned['legacy_'+mode]=native_prior(x,states)
    for pop,w in p.items():learned[pop+'_'+mode]=projection(x,states,w)
folds=np.arange(len(y))%5
pred={k:raw.copy() for k,raw in learned.items()}
for fold in range(5):
    val=folds==fold;train=~val
    trees=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=4,random_state=88,n_jobs=1).fit(x[train],y[train]).predict(x[val])
    ridge=Ridge(4.).fit(x[train],y[train]).predict(x[val])
    for name,v in [('direct_extra',trees),('direct_ridge',ridge),('direct_blend',.5*(trees+ridge))]:
        if name not in pred:pred[name]=np.empty(len(y))
        pred[name][val]=v
    for name,raw in learned.items():
        corr=raw[val]+Ridge(4.).fit(x[train],y[train]-raw[train]).predict(x[val])
        for prefix,v in [('residual_',corr),('blend_',.5*(corr+trees))]:
            key=prefix+name
            if key not in pred:pred[key]=np.empty(len(y))
            pred[key][val]=v
s=io.BytesIO();np.savez_compressed(s,names=np.array(list(pred)),values=np.column_stack(list(pred.values())),ids=ids,folds=folds);sys.stdout.buffer.write(s.getvalue())
'''
    output=remote(adapter,code,data.getvalue())
    with np.load(io.BytesIO(output)) as res:pack=dict(res)
    with np.load(source) as b:
        np.testing.assert_equal(b['train_ids'],pack['ids']);v=pack['values'];y=b['y']
    if v.shape!=(len(y),39):raise ValueError(v.shape)
    from scipy.stats import spearmanr
    metrics={}
    for i,name in enumerate(pack['names']):
        metrics[name]=dict(spearman=float(spearmanr(v[:,i],y).statistic),mae=float(np.mean(abs(y-v[:,i]))))
    bank=folder/'source_cv.npz';save_npz(bank,pack);save_json(folder/'source_cv.json',dict(scope='previously disclosed Chapel Hill source only',
        cells=len(y),folds=5,source=digest(source),native=digest(archive),bank=digest(bank),methods=metrics,receiving_p21_read=0));print({k:metrics[k] for k in ['legacy_intact','uniform_intact','rpe_intact','u2os_intact','blend_legacy_intact','blend_rpe_intact','direct_extra']},flush=True)


if __name__=='__main__':source_validation(Path(sys.argv[1]),Path(sys.argv[2]))
