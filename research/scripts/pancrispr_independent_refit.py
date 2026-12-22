"""Refit the published L200 forest architecture on the historical Chronos patient cohort.

The remote worker consumes a numerical task on stdin and returns a numerical NPZ on
stdout. All study data stay on the external working volume or in remote memory.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestRegressor


PRIMARY='2026-12-05-pancrispr-landmark'
SECOND='2026-12-05-pancrispr-second'
AUDIT='2026-12-05-pancrispr-independent'
PARAMS=dict(n_estimators=96, criterion='squared_error', max_depth=7, min_samples_split=2,
            min_samples_leaf=5, min_weight_fraction_leaf=0., max_features='log2',
            max_leaf_nodes=None, min_impurity_decrease=0., bootstrap=True, max_samples=None,
            ccp_alpha=0., warm_start=False)


def hash_file(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):digest.update(chunk)
    return digest.hexdigest()


def gene_hash(entrez):
    return hashlib.sha256(('pancrispr-goloco-refit-v1:'+str(entrez)).encode()).digest()


def panel(genes):
    return sorted(genes,key=gene_hash)[:512]


def seed(entrez):
    return int.from_bytes(gene_hash(entrez)[:4],'big')


def fit_one(train,y,query,columns,entrez,params=PARAMS):
    used=np.asarray(columns)
    used=used[used>=0]  # The -1 sentinel must never become the last pilot input.
    observed=np.isfinite(y)
    forest=RandomForestRegressor(**params,n_jobs=1,oob_score=False,random_state=seed(entrez))
    forest.fit(train[observed][:,used],y[observed])
    return forest.predict(query[:,used]).astype('f4')


def put_json(path,document):
    path.write_text(json.dumps(document,indent=2,allow_nan=False)+'\n')


def check_specs(root):
    # Reuse the restricted unpickler for archived sklearn objects. Cut immediately
    # before the fitted estimators list. This reads the public header only and skips
    # millions of already fitted tree nodes without instantiating sklearn objects.
    from pancrispr_goloco import ForestReader
    sources=root/'source-archives'/PRIMARY
    archive=sources/'ceres-infer.zip'
    if not archive.exists():archive=sources/'directory-only.partial'
    study=root/'analyses'/PRIMARY
    with np.load(study/'project_all.npz') as z:genes,symbols,columns=z['genes'],z['symbols'],z['features']
    marker=b'X\x0b\x00\x00\x00estimators_'
    expected={**PARAMS,'criterion':'mse','oob_score':True,'min_impurity_split':None}
    widths={};tree_counts=[]
    with zipfile.ZipFile(archive) as bank:
        for gene,symbol,slots in zip(genes,symbols,columns):
            with bank.open('ceres-infer/L200_models/model_rd10_'+symbol+'.pkl') as f:header=f.read(8192)
            stop=header.index(marker)
            # Finish protocol 3's pending dictionary, BUILD the forest and STOP.
            obj=ForestReader(io.BytesIO(header[:stop]+b'ub.')).load()
            differences={k:(v,getattr(obj,k)) for k,v in expected.items() if k!='n_estimators' and v!=getattr(obj,k)}
            tree_counts.append(obj.n_estimators)
            if differences or obj.n_features_!=int((slots>=0).sum()):
                raise ValueError(f'Archived forest parameters differ for {gene} {symbol}: {differences}, inputs {obj.n_features_}')
            widths[obj.n_features_]=widths.get(obj.n_features_,0)+1
    directory=root/'verification'/AUDIT
    expected.pop('n_estimators')
    counts={str(n):tree_counts.count(n) for n in sorted(set(tree_counts))}
    tree_file=directory/'refit_tree_counts.npz';np.savez_compressed(tree_file,genes=genes,n_estimators=tree_counts)
    put_json(directory/'refit_archived_settings.json',dict(verified=len(genes),published_common_parameters=expected,tree_count_distribution=counts,
             tree_counts_sha256=hash_file(tree_file),feature_counts=widths,archive_reference='md5:3811e49729e22d3146d2d57c04f0834c'))
    print('Archived headers verified',len(genes),widths)


def prepare(root):
    first=root/'analyses'/PRIMARY; second=root/'analyses'/SECOND; audit=root/'verification'/AUDIT
    inputs=[first/'inputs.npz',second/'inputs.npz',first/'paired_query.npz',first/'history.npz',first/'project_all.npz',second/'project_all.npz']
    hashes={str(p.relative_to(root)):hash_file(p) for p in inputs}
    with np.load(inputs[0]) as p,np.load(inputs[1]) as s,np.load(inputs[2]) as d,np.load(inputs[3]) as h,np.load(inputs[4]) as m,np.load(inputs[5]) as n:
        for query in (s,d,h):np.testing.assert_array_equal(p['pilot'],query['pilot'])
        for source,z in [(first,p),(second,s)]:
            if hash_file(source/'inputs.npz')!=json.loads((source/'pilot_seal.json').read_text())['input_sha256']:raise ValueError('Pilot receipt differs')
        np.testing.assert_array_equal(p['train_pilot'],s['train_pilot'])
        np.testing.assert_array_equal(m['genes'],n['genes'])
        raw_ids=np.r_[p['ids'],s['ids']]
        np.testing.assert_array_equal(raw_ids,d['ids'])
        if len(set(raw_ids))!=len(raw_ids):raise ValueError('Cohorts overlap')
        ids=np.tile(raw_ids,2);variants=np.repeat(['raw','paired'],len(raw_ids));q=np.vstack([p['test_pilot'],s['test_pilot'],d['test_pilot']])
        if not np.isfinite(q).all():raise ValueError('Missing query after registration')
        genes=m['genes'];where={gene:i for i,gene in enumerate(h['targets'])};y=h['train_y'][:,[where[g] for g in genes]]
        inputs_train=p['train_pilot'];historical_patients=h['patients'];features=m['features'];pilot=h['pilot']
    # Preserve the complete training contract, including the target mapping and seed.
    dest=audit/'refit_training_query.npz'
    if dest.exists():raise FileExistsError(dest)
    np.savez_compressed(dest,genes=genes,features=features,train=inputs_train,y=y,query=q,
                        ids=ids,variants=variants,pilot=pilot,patients=historical_patients)
    put_json(audit/'refit_training_query.json',dict(utc=datetime.now(timezone.utc).isoformat(),training_sha256=hash_file(dest),
             inputs=hashes,params=PARAMS,targets=len(genes),historical=len(historical_patients),primary_n=57,second_n=14,
             panel=panel(genes),runner_sha256=hash_file(Path(__file__))))
    print('Prepared',len(genes),len(ids),file=sys.stderr)


def make_correction(root):
    # The initial 96-tree check remains auditable. A new task corrects only genes
    # for which the released model used a different number of bootstrap trees.
    import shutil
    base=root/'verification'/AUDIT;initial=base/'refit_training_query.npz';dest=base/'refit_author_query.npz'
    if dest.exists():raise FileExistsError(dest)
    with np.load(initial) as z,np.load(base/'refit_tree_counts.npz') as counts:
        np.testing.assert_array_equal(z['genes'],counts['genes']);trees=counts['n_estimators']
    shutil.copyfile(initial,dest);stream=io.BytesIO();np.save(stream,trees)
    with zipfile.ZipFile(dest,mode='a',compression=zipfile.ZIP_DEFLATED) as out:out.writestr('tree_counts.npy',stream.getvalue())
    put_json(base/'refit_author_query.json',dict(utc=datetime.now(timezone.utc).isoformat(),corrected_for_actual_archived_counts=True,
             unchanged=int((trees==96).sum()),requires_rerun=int((trees!=96).sum()),training_sha256=hash_file(dest),source_sha256=hash_file(initial),
             header_settings_sha256=hash_file(base/'refit_archived_settings.json'),runner_sha256=hash_file(Path(__file__))))


def fit_index(i):
    return i,fit_one(TRAIN,Y[:,i],QUERY,FEATURES[i],GENES[i],{**PARAMS,'n_estimators':int(TREES[i])})


def worker(mode,workers):
    # A forked Linux pool shares immutable arrays through copy-on-write. Workers
    # receive target indices, and do not write weights, queries or caches to disk.
    global TRAIN,Y,QUERY,FEATURES,GENES,TREES
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as z:
        TRAIN,Y,QUERY,FEATURES,GENES=z['train'],z['y'],z['query'],z['features'],z['genes']
        ids,variants=z['ids'],z['variants'];TREES=z['tree_counts'] if 'tree_counts' in z.files else np.full(len(GENES),96)
    selection=set(panel(GENES))
    indices=np.flatnonzero(TREES!=96).tolist() if mode=='corrected' else [i for i,g in enumerate(GENES) if (g in selection)==(mode=='panel')]
    if mode=='all':indices=list(range(len(GENES)))
    pred=np.empty((len(QUERY),len(indices)),dtype='f4'); start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for j,(i,values) in enumerate(pool.map(fit_index,indices,chunksize=8)):
            if i!=indices[j]:raise ValueError('Worker index mismatch')
            pred[:,j]=values
            if (j+1)%1024==0:print(j+1,'targets',round(time.monotonic()-start),'seconds',file=sys.stderr,flush=True)
    target=io.BytesIO()
    np.savez_compressed(target,genes=GENES[indices],predictions=pred,ids=ids,variants=variants,
                        query_sha256=hashlib.sha256(np.ascontiguousarray(QUERY).tobytes()).hexdigest(),sklearn_version=sklearn_version,numpy_version=np.__version__,elapsed=time.monotonic()-start,workers=workers)
    sys.stdout.buffer.write(target.getvalue())
    print('Completed',mode,len(indices),'in',round(time.monotonic()-start),'seconds',file=sys.stderr)


def assemble(root):
    audit=root/'verification'/AUDIT; settings=json.loads((audit/'refit_archived_settings.json').read_text());archive=audit/'refit_training_query.npz'
    manifest=json.loads((audit/'refit_training_query.json').read_text())
    if hash_file(archive)!=manifest['training_sha256']:raise ValueError('Training payload changed')
    with np.load(archive) as z:genelist=z['genes'];ids=z['ids'];variants=z['variants']
    if settings['verified']!=len(genelist):raise ValueError('Incomplete published forest inspection')
    pos={gene:i for i,gene in enumerate(genelist)};matrix=np.full((len(ids),len(genelist)),np.nan,dtype='f4');runtime={}
    for mode in ('panel','remainder'):
        path=audit/('refit_'+mode+'.npz')
        with np.load(path) as part:
            np.testing.assert_array_equal(ids,part['ids']);np.testing.assert_array_equal(variants,part['variants']);cols=[pos[g] for g in part['genes']]
            if not np.isnan(matrix[:,cols]).all():raise ValueError('Overlapping forest shards')
            matrix[:,cols]=part['predictions']
            runtime[mode]=dict(sklearn=str(part['sklearn_version']),numpy=str(part['numpy_version']),seconds=float(part['elapsed']),workers=int(part['workers']),sha256=hash_file(path))
    if not np.isfinite(matrix).all():raise ValueError('Missing first-pass predictions')
    revised=json.loads((audit/'refit_author_query.json').read_text())
    if hash_file(audit/'refit_author_query.npz')!=revised['training_sha256'] or revised['source_sha256']!=manifest['training_sha256']:raise ValueError('Input correction differs')
    counts_path=audit/'refit_tree_counts.npz'
    if hash_file(counts_path)!=settings['tree_counts_sha256']:raise ValueError('Published tree counts changed')
    corrected=audit/'refit_corrected.npz'
    with np.load(counts_path) as c,np.load(corrected) as fixed:
        np.testing.assert_array_equal(genelist,c['genes']);cols=np.flatnonzero(c['n_estimators']!=96)
        np.testing.assert_array_equal(genelist[cols],fixed['genes']);np.testing.assert_array_equal(ids,fixed['ids']);np.testing.assert_array_equal(variants,fixed['variants'])
        if not np.isfinite(fixed['predictions']).all():raise ValueError('Invalid corrected forecasts')
        matrix[:,cols]=fixed['predictions']
        runtime['actual_archived_tree_count_correction']=dict(targets=len(cols),seconds=float(fixed['elapsed']),workers=int(fixed['workers']),sha256=hash_file(corrected),
                revised_training_receipt_sha256=hash_file(audit/'refit_author_query.json'))
    panel_cols=[pos[gene] for gene in panel(genelist)]
    np.savez_compressed(audit/'refit_final_panel.npz',genes=genelist[panel_cols],ids=ids,variants=variants,predictions=matrix[:,panel_cols])
    for section in (PRIMARY,SECOND):
        a=root/'analyses'/section;filename=a/'refit.npz';receipt=a/'refit_seal.json'
        if filename.exists() or receipt.exists():raise FileExistsError(filename)
        with np.load(a/'inputs.npz') as q:
            actual=q['ids'];raw={key:i for i,key in enumerate(ids) if variants[i]=='raw'};paired={key:i for i,key in enumerate(ids) if variants[i]=='paired'}
            np.savez_compressed(filename,genes=genelist,ids=actual,patients=q['patients'],predictions=matrix[[raw[k] for k in actual]],paired_predictions=matrix[[paired[k] for k in actual]])
        put_json(receipt,dict(utc=datetime.now(timezone.utc).isoformat(),genes=len(genelist),donors=len(actual),raw_and_paired=True,
                 forecast_sha256=hash_file(filename),archived_settings_sha256=hash_file(audit/'refit_archived_settings.json'),training_receipt_sha256=hash_file(audit/'refit_training_query.json'),shards=runtime))
        print(section,len(actual),hash_file(filename))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    for name in ('check','prepare','make-correction','assemble'):commands.add_parser(name).add_argument('root',type=Path)
    work=commands.add_parser('worker');work.add_argument('shard',choices=['panel','remainder','corrected','all']);work.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.command=='worker':worker(args.shard,args.workers)
    else:{'check':check_specs,'prepare':prepare,'make-correction':make_correction,'assemble':assemble}[args.command](args.root)
