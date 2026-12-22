"""Reproduce the published TrPLet cultured-cell predictor on harmonized organoid RNA."""
import argparse
import hashlib
import io
import json
import re
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def strengths(x, y, column_lengths):
    # The target norm is constant across features. Omit it from each Pearson ranking.
    covariance = x.T @ (y - y.mean(0))
    return np.divide(np.abs(covariance), column_lengths[:, None],
                     out=np.full(covariance.shape, np.nan), where=column_lengths[:, None] > 0)


def at_threshold(strength, count):
    finite = strength[np.isfinite(strength)]
    if not np.any(finite) or not 1 <= count <= len(finite):
        raise ValueError('Insufficient finite variation for the requested feature count')
    threshold = np.partition(finite, len(finite) - count)[len(finite) - count]
    return np.flatnonzero(strength >= threshold)


def top_features(x, y, count, column_lengths=None):
    """Match the authors' threshold rule, including ties at the requested feature count."""
    if column_lengths is None:
        column_lengths = np.linalg.norm(x - x.mean(0), axis=0)
    return at_threshold(strengths(x, y[:, None], column_lengths)[:, 0], count)


def fit_one(x, y, query, model_type, column_lengths=None, scores=None):
    match = re.fullmatch(r'N(\d+)_(SVR|linear_SVR|ridge_regression|lasso_regression|elasticnet_regression)', model_type)
    if not match:
        raise ValueError('Unknown TrPLet model type: ' + model_type)
    estimators = {
        'SVR': SVR(),
        'linear_SVR': SVR(kernel='linear'),
        'ridge_regression': Ridge(alpha=.01),
        'lasso_regression': Lasso(alpha=.01),
        'elasticnet_regression': ElasticNet(alpha=.01),
    }
    count = int(match.group(1))
    selected = top_features(x, y, count, column_lengths) if scores is None else at_threshold(scores, count)
    a, q = x[:, selected], query[:, selected]
    kind = match.group(2)
    if kind in ('SVR','linear_SVR') and len(selected) >= 128:
        # The same libsvm optimization accepts precomputed kernels. BLAS computes the
        # inner products together, avoiding thousands of repeated scalar kernel calls.
        gram = a @ a.T
        cross = q @ a.T
        if kind == 'SVR':
            gamma = 1 / (a.shape[1] * a.var())
            norms = np.diag(gram)
            gram = np.exp(-gamma * np.maximum(0, norms[:,None] + norms[None,:] - 2*gram))
            cross = np.exp(-gamma * np.maximum(0, (q*q).sum(1)[:,None] + norms[None,:] - 2*cross))
        return SVR(kernel='precomputed').fit(gram,y).predict(cross)
    return estimators[kind].fit(a,y).predict(q)


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


FIGURE_GENES = set('ESR1 HNRNPH1 SCD KRAS ENO1 ERBB2 PROX1 ELMO2 CDK6'.split())


def selected_phase(genes, groups, phase, supported=None):
    if phase == 'named':
        wanted = np.isin(genes, list(FIGURE_GENES))
    elif phase == 'all':
        wanted = np.ones(len(genes), bool)
    else:
        wanted = groups == 'genome' if phase == 'genome' else groups != 'genome'
    return wanted if supported is None else wanted & supported


def prepare(source, studies, output):
    expr_file = source/'trplet/Expression_23Q2.csv'
    chronos_file = source/'trplet/CRISPR_DepMap_23Q2_Score_Chronos.csv'
    registry_file = source/'trplet/summary_sheet_bestmodel_bestMpermodel_noKNN.csv'
    registry = pd.read_csv(registry_file)
    registry = registry.loc[registry.Correl_Coeffs_5CV >= .2].set_index('Gene_Name')
    if not registry.index.is_unique:
        raise ValueError('Repeated targets in author registry')
    assay = studies/'2026-11-30-organoid-assay'
    with np.load(assay/'forecast.npz') as predictions, np.load(assay/'queries.npz') as broad:
        study_genes = predictions['genes'][predictions['eligible']].tolist()
        q = broad['expr']
        input_names = broad['genes'].tolist()
        query_ids = broad['ids'].tolist()
        prior = set(broad['prior'])
    with np.load(studies/'2026-11-30-organoid-fitness/org_inputs.npz') as organoids:
        if organoids['genes'].tolist() != input_names:
            raise ValueError('Harmonized expression axes differ between studies')
        q = np.vstack([q, organoids['expr']])
        query_ids += organoids['ids'].tolist()
    if len(set(query_ids)) != len(query_ids):
        raise ValueError('Ambiguous query sample IDs')
    classes = pd.read_csv(source/'minipool_candidate_classes.csv').set_index('gene').category
    study_genes = set(study_genes)
    panel = list((set(registry.index) | set(classes.index) | FIGURE_GENES) & (study_genes | prior))
    def group(gene):
        if gene in prior: return 'prior20'
        if gene in classes.index: return classes[gene]
        if gene in FIGURE_GENES: return 'named_figure'
        return 'genome'
    group_order = ['Test_gene','prior20','named_figure','Positive_control','Negative_control','genome']
    panel.sort(key=lambda g:(group_order.index(group(g)),g))
    expr_columns = pd.read_csv(expr_file, nrows=0).columns.tolist()
    chronos_columns = pd.read_csv(chronos_file,nrows=0).columns
    panel = [g for g in panel if g in chronos_columns]
    # The upstream cell-line workflow intersects gene symbols after appending "_x" to both axes.
    # Preserve that feature ordering at a fixed Python hash seed for coordinate-descent replay.
    query_cols = [g+'_x' for g in input_names]
    source_cols = [g+'_x' for g in expr_columns[8:]]
    features = [s[:-2] for s in list(set(query_cols) & set(source_cols))]
    exp = pd.read_csv(expr_file, usecols=['depmap_id',*features]).set_index('depmap_id')
    effects = pd.read_csv(chronos_file, usecols=[chronos_columns[0],*panel]).set_index(chronos_columns[0])
    if not exp.index.is_unique or not effects.index.is_unique:
        raise ValueError('Ambiguous training cell lines')
    lines = sorted(set(exp.index) & set(effects.index))
    x = exp.loc[lines,features].to_numpy(dtype=float)
    y = effects.loc[lines,panel].to_numpy(dtype=float)
    q = q[:,pd.Index(input_names).get_indexer(features)].astype(float)
    if not np.isfinite(q).all(): raise ValueError('Harmonized expression includes nonfinite values')
    usable_features = np.isfinite(x).all(axis=0) & (x.std(0)>0)
    usable_targets = np.isfinite(y).all(axis=0) & (y.std(0)>0)
    failed = np.asarray(panel)[~usable_targets].tolist()
    panel = np.asarray(panel)[usable_targets]
    shared_train_ids = sorted(set(query_ids) & set(lines))
    with zipfile.ZipFile(source/'validation.zip') as archive:
        def table(suffix):
            paths=[path for path in archive.namelist() if path.endswith('/'+suffix)]
            if len(paths)!=1: raise ValueError('Ambiguous public model registry: '+suffix)
            return pd.read_csv(archive.open(paths[0]))
        exclusions=table('frozen_cohort/sanger_independent_cohort_excluded_14.csv')
        aliases = set(exclusions.broad_model_id.dropna())
        depmap26 = table('09_broad_donor_sensitivity_revision/inputs/Model.csv')
    shared_aliases=sorted(aliases & set(lines))
    audit_sources=[source/'trplet/Model_23Q2.csv',source/'depmap24q4/Model.csv']
    meta23,meta24=(pd.read_csv(path) for path in audit_sources)
    excluded=set(query_ids) | aliases
    exposed=set(shared_train_ids)
    donor_details={}
    for version,meta in [('23Q2',meta23),('24Q4',meta24),('26_registry',depmap26)]:
        meta=meta.dropna(subset=['PatientID']).set_index('ModelID')
        training_donors=set(meta.loc[meta.index.isin(lines),'PatientID'])
        target_donors=set(meta.loc[meta.index.isin(set(query_ids)|aliases),'PatientID'])
        exposed.update(set(meta.loc[meta.PatientID.isin(training_donors)].index) & set(query_ids))
        relatives=set(meta.loc[meta.PatientID.isin(target_donors)].index) & set(lines)
        excluded.update(relatives)
        donor_details[version]={'documented_query_donors':len(target_donors),
                                'additional_training_relatives':sorted(relatives-set(query_ids)-aliases)}
    clean=~np.isin(lines,list(excluded))
    supported=np.isin(panel,registry.index)
    growth=meta23.set_index('ModelID').GrowthPattern.reindex(shared_train_ids).fillna('unavailable')
    output.mkdir(exist_ok=True,parents=True)
    # Keep raw source expression. Both query and training use exactly the same fitted StandardScaler.
    np.savez_compressed(output/'train.npz', x=x[:,usable_features],y=y[:,usable_targets],q=q[:,usable_features],
                        target=panel, estimator=registry.Model_Type.reindex(panel).fillna('unregistered').to_numpy(str),
                        supported=supported,clean=clean,
                        group=np.array([group(g) for g in panel]),query_ids=np.array(query_ids),
                        features=np.asarray(features)[usable_features],lines=np.array(lines))
    coverage=dict(source_hashes={p.name:digest(p) for p in (expr_file,chronos_file,registry_file)},
                 source_training_lines=len(lines),query_expression_features=len(input_names),
                 shared_expression_features=len(features),usable_expression_features=int(usable_features.sum()),
                 registry_genes=len(registry),target_groups=pd.Series([group(g) for g in panel[supported]]).value_counts().to_dict(),
                 cleaned_training_lines=int(clean.sum()),identified_source_exposure=sorted(exposed),donor_audit=donor_details,
                 recorded_growth_for_overlapping_models=growth.to_dict(),
                 additional_fixed_recipe_targets=int((~supported).sum()),
                 unavailable_targets=failed,query_ids_seen_in_training=shared_train_ids,
                 sanger_crosswalk_ids_checked=len(set(aliases)),sanger_crosswalk_ids_seen_in_training=shared_aliases,
                 train_sha256=digest(output/'train.npz'))
    native_history=[lines.index(s) for s in shared_train_ids]
    np.savez_compressed(output/'historical_same_model.npz',ids=shared_train_ids,genes=panel,fitness=y[native_history][:,usable_targets])
    (output/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')


def chunk_starts(targets, shard, shards):
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError('A shard index must be between zero and the shard count')
    return range(10*shard, targets, 10*shards)


def train(input_file, output, phase, limit=None, variant='canonical', shard=0, shards=1):
    with np.load(io.BytesIO(sys.stdin.buffer.read()) if input_file=='-' else input_file) as d:
        use=d['clean'] if variant!='canonical' else np.ones(len(d['lines']),bool)
        raw=d['x'][use]
        scaler=StandardScaler().fit(raw)
        x=scaler.transform(raw);q=scaler.transform(d['q']);y=d['y'][use]
        genes=d['target'];types=d['estimator'];groups=d['group'];ids=d['query_ids'];support=d['supported']
        if variant=='fixed':
            types=np.repeat('N5000_SVR',len(genes));support=None
    norms = np.linalg.norm(x-x.mean(0),axis=0)
    indices = np.flatnonzero(selected_phase(genes,groups,phase,support))
    if limit is not None:indices=indices[:limit]
    output.mkdir(exist_ok=True,parents=True)
    for begin in chunk_starts(len(indices),shard,shards):
        ix=indices[begin:begin+10]
        target=output/f'{phase}-{begin:05d}.npz'
        if target.exists():
            with np.load(target) as saved:
                if not np.array_equal(saved['genes'],genes[ix]) or not np.array_equal(saved['ids'],ids):
                    raise ValueError('Checkpoint has different axes')
            continue
        forecasts=[];warned=[];start=time.monotonic()
        scores = strengths(x,y[:,ix],norms)
        for j,i in enumerate(ix):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                forecasts.append(fit_one(x,y[:,i],q,types[i],scores=scores[:,j]))
                if any(issubclass(w.category,ConvergenceWarning) for w in caught):warned.append(genes[i])
        tmp=target.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.savez_compressed(f,genes=genes[ix],group=groups[ix],ids=ids,estimator=types[ix],
                                warnings=np.asarray(warned,dtype=str),p=np.array(forecasts).T)
        tmp.replace(target)
        print('Completed',target.name,ix.size,'genes in',round(time.monotonic()-start,1),'seconds',flush=True)


def seal(input_file, chunks, output, phase, variant='canonical'):
    with np.load(input_file) as d:
        support=None if variant=='fixed' else d['supported']
        expect=d['target'][selected_phase(d['target'],d['group'],phase,support)]
        ids=d['query_ids']
    genes=[];methods=[];groups=[];warnings=[];predictions=[]
    phases=['panel','genome'] if phase=='all' else [phase]
    files=[p for section in phases for p in sorted(chunks.glob(section+'-*.npz'))]
    for p in files:
        with np.load(p) as f:
            if not np.array_equal(f['ids'],ids):raise ValueError('Different query samples in chunk')
            genes.extend(f['genes']);methods.extend(f['estimator']);groups.extend(f['group']);warnings.extend(f['warnings'])
            predictions.append(f['p'])
    if genes!=expect.tolist():raise ValueError('Incomplete target set')
    values=np.hstack(predictions)
    if not np.isfinite(values).all():raise ValueError('Nonfinite predictions')
    output.mkdir(exist_ok=True,parents=True)
    bank=output/(phase+'_predictions.npz')
    np.savez_compressed(bank,genes=genes,estimator=methods,group=groups,ids=ids,p=values)
    receipt=dict(file=bank.name,variant=variant,sha256=digest(bank),training_sha256=digest(input_file),genes=len(genes),samples=len(ids),
                 target_groups=pd.Series(groups).value_counts().to_dict(),estimator_warnings=warnings)
    (output/(phase+'_seal.json')).write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='operation',required=True)
    prep=sub.add_parser('prepare')
    for name in ['source','studies','output']: prep.add_argument(name,type=Path)
    fit=sub.add_parser('train');fit.add_argument('input');fit.add_argument('output',type=Path)
    fit.add_argument('phase',choices=['named','panel','genome']);fit.add_argument('--limit',type=int)
    fit.add_argument('--shard',type=int,default=0);fit.add_argument('--shards',type=int,default=1)
    fit.add_argument('--variant',choices=['canonical','scrubbed','fixed'],default='canonical')
    lock=sub.add_parser('seal')
    for name in ['input','chunks','output']: lock.add_argument(name,type=Path)
    lock.add_argument('phase',choices=['named','panel','genome','all'])
    lock.add_argument('--variant',choices=['canonical','scrubbed','fixed'],default='canonical')
    a=p.parse_args()
    if a.operation=='prepare': prepare(a.source,a.studies,a.output)
    elif a.operation=='train': train(a.input,a.output,a.phase,a.limit,a.variant,a.shard,a.shards)
    else: seal(a.input,a.chunks,a.output,a.phase,a.variant)
