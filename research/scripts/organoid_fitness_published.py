"""Bridge the frozen Sanger organoid model to an external published RNA benchmark."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.svm import SVR

import organoid_fitness as org


def match_symbols(symbols, keys, info):
    """Exact symbols take precedence; ambiguous aliases are never used."""
    positions = {str(k): i for i, k in enumerate(keys)}
    exact, aliases = {}, {}
    for row in info.itertuples(index=False):
        key = 'ENTREZ:' + str(row.GeneID)
        if key not in positions:
            continue
        exact.setdefault(row.Symbol, set()).add(positions[key])
        for synonym in str(row.Synonyms).split('|'):
            if synonym != '-':
                aliases.setdefault(synonym, set()).add(positions[key])
    out = []
    for symbol in symbols:
        matches = exact.get(symbol, aliases.get(symbol, set()))
        out.append(next(iter(matches)) if len(matches) == 1 else -1)
    return np.array(out)


def select_broad(ids, donors, excluded):
    excluded_donors = set(donors[np.isin(ids, list(excluded))])
    return ~np.isin(donors, list(excluded_donors))


def calibrate(x, y, query):
    """Gene-wise slope with ten training observations worth of ridge shrinkage."""
    centered = x - x.mean(0)
    slopes = np.sum(centered * (y - y.mean(0)), axis=0) / (
        (len(x) + 10) * x.var(0) + 1e-10)
    return y.mean(0) + (query - x.mean(0)) * slopes


def trplet(x, y, query, tissue, new_tissue, n_features=5000):
    """Expression-only TrPLet recipe refitted on identical organoid source samples."""
    groups = np.unique(tissue)
    a = np.column_stack([x, np.array(tissue)[:, None] == groups]).astype(float)
    b = np.column_stack([query, np.array(new_tissue)[:, None] == groups]).astype(float)
    valid = a.std(0) > 1e-8
    mu, sigma = a[:,valid].mean(0), a[:,valid].std(0)
    a = (a[:,valid] - mu) / sigma
    b = (b[:,valid] - mu) / sigma
    # For a fixed target, correlation ranking equals covariance ranking after feature scaling.
    ranks = np.abs(a.T @ (y - y.mean(0)))
    preds = []
    for j in range(y.shape[1]):
        r = ranks[:,j]
        cutoff = np.partition(r, max(0, len(r)-n_features))[max(0, len(r)-n_features)]
        cols = r >= cutoff
        estimator = SVR().fit(a[:,cols], y[:,j])
        preds.append(estimator.predict(b[:,cols]))
    return np.column_stack(preds)


def member(archive, suffix):
    matches = [name for name in archive.namelist() if name.endswith('/'+suffix)]
    if len(matches) != 1:
        raise ValueError('Ambiguous archive member '+suffix)
    return matches[0]


BROAD = '02_broad94_exploratory_transfer/'
SANGER = '03_sanger148_blinded_external_validation/'


def prepare(folder, source, org_folder, passports):
    if hashlib.sha256((source/'validation.zip').read_bytes()).hexdigest() != '64b8955ec6b5874774cd1dc1e4996e37141d18b375371c3eb7c3555e4f647e21':
        raise ValueError('Published archive version changed')
    with np.load(org_folder/'org_inputs.npz') as data:
        genes, ids = data['genes'], data['ids']
        panel_genes = set(genes[data['panel']])
        dev_expr = data['expr'][~data['held']]
    models = pd.read_csv(passports).set_index('model_id').loc[ids]
    info = pd.read_csv(source/'Homo_sapiens.gene_info.gz', sep='\t', usecols=['GeneID','Symbol','Synonyms'])
    with zipfile.ZipFile(source/'validation.zip') as z:
        def csv(s): return pd.read_csv(z.open(member(z,s)))
        def arr(s): return np.load(io.BytesIO(z.read(member(z,s))), allow_pickle=False)
        panel = csv(SANGER+'frozen_cohort/locked_target_panel_20.csv').set_index('target_key')
        panel = panel[panel.gene_symbol.isin(genes) & ~panel.gene_symbol.isin(panel_genes)]
        sg_registry = csv(SANGER+'model_input_and_pre_outcome_lock/sanger_model_registry_148.csv').set_index('SangerID')
        link = sg_registry.ModelID.reindex(models.model_name).to_numpy()
        sg_avail = pd.notna(link)
        direct = 'locked_predictions/blinded_new_3d_predictions.csv'
        def pubframe(s, prefix, link):
            return csv(s).set_index('ModelID').reindex(link)[[prefix+k for k in panel.index]].to_numpy(float)
        sg_pred = pubframe(SANGER+direct, 'prediction|', link)
        sg_lin = pubframe(SANGER+'model_input_and_pre_outcome_lock/blinded_lineage_only_predictions.csv','lineage_prediction|',link)
        br_ids = arr(BROAD+'inputs/external_model_ids.npy').astype(str)
        registry = csv(BROAD+'inputs/external_test_registry_blinded.csv').set_index('ModelID').loc[br_ids]
        donor = csv('09_broad_donor_sensitivity_revision/results/broad94_donor_mapping.csv').set_index('ModelID').loc[br_ids]
        excluded = csv(SANGER+'frozen_cohort/sanger_independent_cohort_excluded_14.csv').broad_model_id.dropna().tolist()
        keep = select_broad(br_ids,donor.conditional_resampling_group.to_numpy(str),set(excluded+['ACH-002730']))
        raw = arr(BROAD+'inputs/X3D_expression.npy')
        ix = match_symbols(genes,arr(BROAD+'inputs/expression_gene_keys.npy'),info)
        expr = np.tile(np.median(dev_expr,axis=0),(keep.sum(),1))
        expr[:,ix>=0] = raw[keep][:, ix[ix>=0]]
        missing = ~np.isfinite(expr)
        expr = np.where(missing,np.median(dev_expr,axis=0),expr)
        br_pred = pubframe(BROAD+direct,'prediction|',br_ids)
        br_keys = arr(BROAD+'inputs/locked_target_keys.npy').tolist()
        br_lin = arr(BROAD+'analysis_results/lineage_only_3d_predictions.npy')[:,[br_keys.index(k) for k in panel.index]]
        tissue = registry.OncotreeLineage.replace({'Bowel':'Large Intestine','Ovary/Fallopian Tube':'Ovary'}).copy()
        upper = tissue.eq('Esophagus/Stomach')
        tissue.loc[upper & registry.OncotreeCode.eq('ESCA')] = 'Esophagus'
        tissue.loc[upper & registry.OncotreeCode.isin(['DSTAD','STAD'])] = 'Stomach'
    if len(set(ids))!=len(ids) or not pd.Series(link[sg_avail]).is_unique:
        raise ValueError('Sanger sample alignment is ambiguous')
    output = dict(genes=panel.gene_symbol.to_numpy(str), sg_avail=sg_avail, sg_pred=sg_pred, sg_lin=sg_lin,
                  br_ids=br_ids[keep], br_group=donor.conditional_resampling_group.to_numpy(str)[keep],
                  br_known=donor.donor_known.to_numpy(bool)[keep],br_pred=br_pred[keep],br_lin=br_lin[keep],
                  br_expr=expr.astype('f4'), br_tissue=tissue.to_numpy(str)[keep])
    checks = dict(published_targets=len(panel), excluded_broad=br_ids[~keep].tolist(), mapped_rna=int((ix>=0).sum()),
                  required_rna=len(genes), imputed_nonfinite=int(missing.sum()), sanger_matched=int(sg_avail.sum()),
                  gene_registry_sha256=hashlib.sha256((source/'Homo_sapiens.gene_info.gz').read_bytes()).hexdigest())
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'bridge.npz', **output)
    (folder/'input_coverage.json').write_text(json.dumps(checks,indent=2)+'\n')


def organoid_candidates(x, y, q, tissue, qt, panel, fit, target):
    base = org.base(x,y,q,tissue,qt,panel,None)
    dev = np.median(np.abs(y-np.median(y,axis=0)),axis=0)
    panel_mask = np.ones(len(dev),bool)
    panel_mask[panel] = False
    group = np.searchsorted(np.quantile(dev[panel_mask],[.25,.5,.75]),dev[target])
    mixture = np.zeros((len(q),len(target)))
    for j,name in enumerate(fit['base']):
        weights = np.array(fit['group_weights'])[group,j]
        mixture += base[name][:,target] * weights
    left,right,w = fit['selected']
    return {'registered_organoid':mixture, 'selected_organoid':(w*base[left]+(1-w)*base[right])[:,target],
            'source_mean':base['mean'][:,target],'source_median':base['median'][:,target],
            'tissue_median':base['tissue_median'][:,target]}


def predict(folder, org_folder):
    with np.load(org_folder/'org_inputs.npz') as d, np.load(folder/'bridge.npz') as ext:
        h=d['held']; common=ext['sg_avail'];use_h=h & common
        x=d['expr'][~h];y=d['y'];t=d['tissue'][~h];panel=d['panel']
        fit=json.loads((org_folder/'org_rna_fit.json').read_text())
        cols=np.array([d['genes'].tolist().index(g) for g in ext['genes']])
        q=np.concatenate([d['expr'][use_h],ext['br_expr']])
        qt=np.concatenate([d['tissue'][use_h],ext['br_tissue']])
        pub=np.concatenate([ext['sg_pred'][use_h],ext['br_pred']])
        src_pub=ext['sg_pred'][~h][common[~h]]
        train_truth=y[common[~h]][:,cols]
        forecasts=organoid_candidates(x,y,q,t,qt,panel,fit,cols)
        forecasts.update(published_2d=pub, published_lineage=np.vstack([ext['sg_lin'][use_h],ext['br_lin']]),
                         published_adapted=calibrate(src_pub,train_truth,pub), trplet_refit=trplet(x,y[:,cols],q,t,qt))
        # Fit the hybrid only to development-patient residuals from patient-held base predictions.
        ids=d['patient'][~h]
        order=sorted(set(ids),key=lambda s:hashlib.sha256(('organoid-folds:'+s).encode()).hexdigest())
        fold=np.array([order.index(pt)%5 for pt in ids])
        oof=np.empty((len(x),len(cols)))
        for i in range(5):
            train=fold!=i
            oof[~train]=organoid_candidates(x[train],y[train],x[~train],t[train],t[~train],panel,fit,cols)['registered_organoid']
        residual=train_truth-oof[common[~h]]
        forecasts['organoid_plus_published']=forecasts['registered_organoid']+calibrate(src_pub,residual,pub)
        with np.load(org_folder/'org_rna.npz') as original:
            target_ix=[original['genes'].tolist().index(g) for g in ext['genes']]
            frozen=original['predictions'][original['methods'].tolist().index('variance_adaptive_stack'),common[h]][:,target_ix]
        np.testing.assert_allclose(forecasts['registered_organoid'][:len(frozen)],frozen,atol=1e-5)
        if not all(np.isfinite(f).all() for f in forecasts.values()): raise ValueError('Nonfinite forecast')
        np.savez_compressed(folder/'locked.npz',methods=np.array(list(forecasts)),predictions=np.stack(list(forecasts.values())),
                            genes=ext['genes'],sg_ids=d['ids'][use_h],sg_group=d['patient'][use_h],
                            br_ids=ext['br_ids'],br_group=ext['br_group'],br_known=ext['br_known'])
    names=['bridge.npz','input_coverage.json','locked.npz']
    (folder/'seal.json').write_text(json.dumps({n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in names},indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['prepare','predict'])
    ap.add_argument('folder',type=Path);ap.add_argument('org_folder',type=Path)
    ap.add_argument('--source',type=Path);ap.add_argument('--passports',type=Path)
    args=ap.parse_args()
    if args.mode=='prepare':prepare(args.folder,args.source,args.org_folder,args.passports)
    else:predict(args.folder,args.org_folder)
