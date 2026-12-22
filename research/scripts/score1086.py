"""Cross-fit the dose estimator. Separately test response representation transfer."""
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
from scripts.response1083 import aggregate, split, score
from scripts.response1079 import moment, signatures, smooth
from scripts.inventory1082 import families
from scripts.atlas1086 import kernel_model,shared


def design(x,labels,query):
    dose=labels[:,2].astype(float)
    mean=x.mean(0)
    by_dose={d:x[dose==d].mean(0) for d in np.unique(dose)}
    by_drug={k:np.flatnonzero(labels[:,1]==k) for k in np.unique(labels[:,1])}
    terms=[]
    for row in query:
        idx=by_drug[row[1]]
        d=float(row[2])
        distance=np.log10(dose[idx]/d)
        weights=1/(1+abs(distance))
        pooled=x[idx].mean(0)
        exact=x[idx[distance==0]].mean(0) if np.any(distance==0) else pooled
        terms.append([mean,by_dose.get(d,mean),pooled,weights@x[idx]/weights.sum(),exact,
                      np.sign(distance)@x[idx]/len(idx)])
    return np.asarray(terms).transpose(0,2,1)


def nested(x,labels,query):
    gram=np.zeros((6,6))
    rhs=np.zeros(6)
    for plate in np.unique(labels[:,4]):
        fit,test,_=split(labels,plate)
        if not len(test):
            continue
        assert not np.intersect1d(labels[fit,0],labels[test,0]).size
        z=design(x[fit],labels[fit],labels[test]).reshape(-1,6)
        gram+=z.T@z/len(z)
        rhs+=z.T@x[test].ravel()/len(z)
    beta=np.linalg.solve(gram+.01*np.trace(gram)/6*np.eye(6),rhs)
    return design(x,labels,query)@beta


def run(root):
    folder=root/'atlas'
    sources=json.loads((folder/'sources.json').read_text())
    panel=np.load(folder/'panels.npy')
    teams={}
    for key,entry in sources.items():
        values=np.load(folder/Path(key).with_suffix('.npz'))['x']
        teams.setdefault(entry['team'],[]).append(values)
    batches=[np.vstack(teams[k]) for k in sorted(teams)]
    folder0=root/'acquisition'
    symbols=pq.read_table(folder0/'gene_metadata.parquet',columns=['gene_symbol']).column(0).to_pylist()
    records=json.loads((folder0/'single_drug_perturbations-v1.0.json').read_text())
    aux,groups=signatures(records,symbols)
    connected,_=families([r for r in records if r['organism']=='human'])
    groups=np.array([connected[k] for k in groups])
    files=sorted((root/'tahoe').glob('train-*.npz'))
    labels=np.concatenate([np.load(x)['labels'] for x in files])
    matrix=np.concatenate([np.load(x)['response'] for x in files])
    previous=json.loads(Path('results/response1083.json').read_text())
    results={}
    for plate,row in previous['per_plate'].items():
        tr,q,exact=split(labels,plate)
        with np.load(root/'blocked'/(plate+'.npz')) as archive:
            np.testing.assert_equal(archive['train'],tr)
            np.testing.assert_equal(archive['test'],q)
            genes=archive['genes']
            visible=matrix[np.ix_(q,genes[:512])].astype(float)
            keep=np.isfinite(visible).all(0)
            h=int(keep.sum())
            selected=np.r_[genes[:512][keep],genes[512:]]
            x=matrix[np.ix_(tr,selected)].astype(float)
            assert h==row['visible'] and np.isfinite(x).all()
            imputed={k[2:]:archive[k] for k in archive.files if k.startswith('i_')}
            forecasts={k[2:]:archive[k] for k in archive.files if k.startswith('f_')}
        # The forecasting path never receives visible or hidden test expression.
        forecasts['nested']=nested(x[:,h:],labels[tr],labels[q])
        v=visible[:,keep]
        kernel=kernel_model(x[:,:h],x[:,h:],v)
        imputed.update(kernel=kernel,kernel_without_atlas=.5*(kernel+imputed['average_joint']))
        main=moment(x,np.arange(len(x)))
        prior=moment(aux[:,selected].astype(float),groups)
        index=np.searchsorted(panel,selected)
        np.testing.assert_equal(panel[index],selected)
        _,base=smooth(.8*main+.2*prior,np.zeros((1,x.shape[1])),v)
        imputed['grouped_control']=.5*kernel+.25*base+.125*(imputed['nearest']+imputed['ridge'])
        for n in [1,2,4,len(batches)]:
            extra=shared(batches[:n],index)
            _,projection=smooth(.7*main+.2*prior+.1*extra,np.zeros((1,x.shape[1])),v)
            blended=.5*projection+.25*(imputed['nearest']+imputed['ridge'])
            imputed['atlas'+str(n)]=.5*(kernel+blended)
        np.savez_compressed(folder/('new_'+plate+'.npz'),nested=forecasts['nested'],**imputed)
        y=matrix[np.ix_(q,genes[512:])].astype(float)
        report={}
        for name,bank,idx in [('forecast',forecasts,slice(None)),('exact',forecasts,exact),
                              ('impute',imputed,slice(None))]:
            report[name]={k:score(y[idx],p[idx],labels[q,0][idx]) for k,p in bank.items()}
            for k,entry in row[name].items():
                assert report[name][k]==entry
        results[plate]=report
        print(plate,flush=True,file=sys.stderr)
    total={task:{k:aggregate([r[task][k] for r in results.values()]) for k in report[task]}
           for task in report}
    print(json.dumps(dict(sources=sources,teams=sorted(teams),macro=total,per_plate=results),
                     indent=2,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
