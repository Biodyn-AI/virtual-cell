"""Freeze baseline-RNA-only pancreatic organoid drug forecasts without receiving response values."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

from organoid_pharmacotyping import percentiles, ranks
from organoid_trplet import digest


DRUGS = ['Gemcitabine', 'Paclitaxel', '5-FU', 'Oxaliplatin']
SHEETS = ['GEM profile', 'PAC profile', '5FU profile', 'OXA profile']
MECHANISM = [
    {'SLC29A1':-1, 'DCK':-1, 'CDA':1, 'RRM1':1, 'RRM2':1},
    {'ABCB1':1, 'TUBB3':1},
    {'TYMS':1, 'DPYD':1, 'UMPS':-1},
    {'ERCC1':1, 'ERCC2':1, 'ATP7A':1, 'ATP7B':1, 'SLC31A1':-1},
]
PENALTIES = (.1, 1., 10.)


def donor_assays(meta, assays):
    rows = {}
    for patient, group in meta.groupby('Patient number'):
        # A partial set cannot be aligned to expression rows using only a case ID.
        if group.Organoid.isin(assays.index).all():
            rows[int(patient)] = assays.loc[group.Organoid].mean(0, skipna=False)
    return pd.DataFrame.from_dict(rows, orient='index').sort_index()


def standardize(values):
    values = np.asarray(values, dtype=float)
    sd = values.std(0)
    return np.divide(values-values.mean(0), sd, out=np.zeros_like(values), where=sd>1e-8)


def published_scores(expression, signatures):
    scores, coverage = [], {}
    for drug, genes in signatures.items():
        present = [g for g in genes if g in expression and expression[g].std() > 1e-8]
        coverage[drug] = dict(listed=len(genes), used=len(present), missing=sorted(set(genes)-set(present)))
        if len(present) < .75*len(genes):
            raise ValueError(f'Insufficient signature coverage for {drug}')
        # The source S5 lists mark sensitivity. Negate the score to rank larger AUC first.
        scores.append(percentiles(-standardize(expression[present]).mean(1)))
    return np.column_stack(scores), coverage


def symbol_mapper(reference):
    info = pd.read_csv(reference, sep='\t', usecols=['Symbol','Synonyms'])
    direct = set(info.Symbol.dropna())
    aliases = {}
    for symbol, synonyms in info.itertuples(index=False):
        for alias in str(synonyms).split('|'):
            if alias != '-' and alias not in direct:
                aliases.setdefault(alias, set()).add(symbol)
    return {**{a:next(iter(group)) for a, group in aliases.items() if len(group)==1},
            **{s:s for s in direct}}


def inputs(source, reference, cohort):
    names = symbol_mapper(reference)
    geo = pd.read_csv(source/'GSE194249_PDPCOs_FPKM.txt.gz', sep='\t', index_col='GeneSymbol')
    if not geo.columns.is_unique or not set(cohort) <= set(geo):
        raise ValueError('Receiving RNA sample roster is ambiguous or incomplete')
    query = geo.loc[:,cohort].T
    if not np.isfinite(query).all().all() or query.min().min()<0:
        raise ValueError('Unexpected receiving FPKM values')
    query = np.log2(query.div(query.sum(1),axis=0)*1e6+1)
    query.columns = [names.get(g,g) for g in query]
    query = query.loc[:,~query.columns.duplicated(keep=False)]
    donor = pd.read_excel(source/'tiriac-s1.xlsx',sheet_name='Patient-Derived Organoid Cohort',header=1)
    donor = donor[donor.RNAseq.eq('YES')]
    manifest = pd.read_csv(source/'tiriac_gdc_manifest.csv')
    expected = donor.assign(tissue_type=donor.Tumor.map({'YES':'Tumor','NO':'Normal'})).groupby(['Patient number','tissue_type']).size()
    actual = manifest.groupby(['case_submitter_id','tissue_type']).size()
    if expected.to_dict()!=actual.to_dict():
        raise ValueError('GDC case IDs, tissue or specimen counts differ from S1')
    assays = pd.read_excel(source/'tiriac-s4.xlsx',sheet_name='Chemo ',header=1).set_index('Sample ID')
    source_auc = donor_assays(donor[donor.Tumor.eq('YES')], assays[DRUGS])
    samples, patients = [], []
    for row in manifest[manifest.tissue_type.eq('Tumor')].itertuples():
        path = source/'tiriac_gdc_open_rna'/row.file_name
        if digest(path)!=row.sha256:
            raise ValueError('GDC source file differs from its public manifest')
        if row.case_submitter_id not in source_auc.index:
            continue
        raw = pd.read_csv(path,sep='\t',comment='#',usecols=['gene_name','gene_type','tpm_unstranded'])
        raw = raw.loc[raw.gene_type.eq('protein_coding')].set_index('gene_name')
        raw.index = [names.get(g,g) for g in raw.index]
        samples.append(np.log2(1+raw.loc[~raw.index.duplicated(keep=False),'tpm_unstranded']))
        patients.append(row.case_submitter_id)
    train = pd.DataFrame(samples,index=patients).groupby(level=0).mean().loc[source_auc.index]
    common = sorted(set(train) & set(query))
    train = train[common]
    if not np.isfinite(train).all().all():
        raise ValueError('Nonfinite Tiriac-source RNA')
    sig = {}
    for drug, sheet in zip(DRUGS,SHEETS):
        s = pd.read_excel(source/'tiriac-s5.xlsx',sheet_name=sheet,header=3)
        sym = [names.get(g,g) for g in s.loc[s.rho < 0,'symbol']]
        if len(sym)!=len(set(sym)):
            raise ValueError('Ambiguous original signature symbol '+drug)
        sig[drug] = sym
    public, coverage = published_scores(query, sig)
    return train, query[common], source_auc, public, coverage


def ridge(x, y, query, strength):
    ok = np.isfinite(y)
    a = x[ok]; y = y[ok]
    origin = y.mean()
    # Kernel normalization keeps a fixed penalty comparable across panel sizes.
    centered = a - a.mean(0)
    kernel = centered @ centered.T / a.shape[1]
    weights = np.linalg.solve(kernel+strength*np.eye(len(a)), y-origin)
    return np.clip(origin+(query-a.mean(0))@centered.T@weights / a.shape[1],0,1)


def fold_ids(ids):
    ix = sorted(range(len(ids)), key=lambda i:hashlib.sha256(('pdac-rna-v1:'+str(ids[i])).encode()).hexdigest())
    folds = np.empty(len(ids),int); folds[ix] = np.arange(len(ids)) % 5
    return folds


def design(train, query, genes):
    variation = train.var(0)
    active = np.flatnonzero(variation>1e-8)
    ordered = active[np.argsort(-variation[active],kind='stable')]
    x, q = standardize(train), standardize(query)
    pathway = [[i for i,g in enumerate(genes) if g in panel and variation[i]>1e-8] for panel in MECHANISM]
    if any(not cols for cols in pathway):
        raise ValueError('A drug has no available pathway inputs')
    return x, q, ordered, pathway


def forecast_ridges(features, auc, penalties):
    x,q,ordered,pathway = features
    y = ranks(auc)
    whole = ordered[:2000]
    p = np.column_stack([ridge(x[:,whole], y[:,j], q[:,whole], penalties[0]) for j in range(len(DRUGS))])
    mech = np.column_stack([ridge(x[:,ix], y[:,j], q[:,ix], penalties[1]) for j,ix in enumerate(pathway)])
    return p, mech


def choose(train, auc, patients, genes):
    losses = np.zeros((2,len(PENALTIES)))
    fold = fold_ids(patients)
    for k in range(5):
        valid = fold==k
        design_fold = design(train[~valid],train[valid],genes)
        truth = ranks(auc[valid])
        for j,penalty in enumerate(PENALTIES):
            pred = forecast_ridges(design_fold,auc[~valid],(penalty,penalty))
            losses[:,j] += [np.nanmean(np.nanmean(abs(v-truth),axis=0))/5 for v in pred]
    return tuple(PENALTIES[i] for i in np.argmin(losses,axis=1))


def rederived_signature(features, auc):
    """Rebuild the selection rule inside each training fold before evaluating held donors."""
    x,q,ordered,_ = features
    ix = ordered[:10000]
    cols,coverage = [], []
    for j in range(len(DRUGS)):
        ok = np.isfinite(auc[:,j])
        a = standardize(rankdata(x[ok][:,ix],axis=0))
        y = standardize(rankdata(auc[ok,j]))
        rho = np.mean(a*y[:,None],axis=0)
        statistic = abs(rho)*np.sqrt((len(y)-2)/np.maximum(1-rho*rho,1e-12))
        selected = ix[(rho<-.38) & (2*t.sf(statistic,len(y)-2)<.01)]
        coverage.append(len(selected))
        cols.append(percentiles(-q[:,selected].mean(1)) if len(selected) else np.full(len(q),.5))
    return np.column_stack(cols), coverage


def predict(train, query, auc, ids, genes):
    params = choose(train,auc,ids,genes)
    full = design(train,query,genes)
    transcriptome,pathway = forecast_ridges(full,auc,params)
    signature,counts = rederived_signature(full,auc)
    x,q,ordered,mechanism = full
    ix = ordered[:2000]
    common = ridge(x[:,ix], np.nanmean(ranks(auc),axis=1), q[:,ix],params[0])
    directional = np.column_stack([percentiles(q[:,cols]@np.array([MECHANISM[j][genes[i]] for i in cols]))
                                   for j,cols in enumerate(mechanism)])
    return dict(transcriptome_ridge=transcriptome, pathway_ridge=pathway, rederived_signature=signature,
                general_ridge=np.repeat(common[:,None],len(DRUGS),axis=1), pathway_direction=directional,
                rederived_blend=(transcriptome+pathway+.5+.5*(signature-.5))/3),params,counts


def freeze(source, reference, pilotseal, output):
    ids = json.loads(pilotseal.read_text())['cohorts']['shanghai']['ids']
    train,query,auc,published,coverage = inputs(source,reference,ids)
    genes = train.columns.to_numpy(str)
    x,q,y = train.to_numpy(float),query.to_numpy(float),auc.to_numpy(float)
    forecasts,penalties,counts = predict(x,q,y,auc.index.tolist(),genes)
    fold = fold_ids(auc.index.tolist())
    oof = {key:np.full(y.shape,np.nan) for key in forecasts}
    for k in range(5):
        valid = fold==k
        local,_,_ = predict(x[~valid],x[valid],y[~valid],auc.index[~valid].tolist(),genes)
        for key in oof:
            oof[key][valid] = local[key]
    forecasts.update(published_signature=published,published_half=.5+.5*(published-.5),
                     general_signature=np.repeat(published.mean(1)[:,None],len(DRUGS),axis=1),
                     static=np.full(published.shape,.5))
    forecasts['registered_blend'] = (forecasts['transcriptome_ridge']+forecasts['pathway_ridge']+forecasts['published_half'])/3
    for missing,first,second in [('pathway','transcriptome_ridge','published_half'),
                                 ('published_signature','transcriptome_ridge','pathway_ridge'),
                                 ('transcriptome','pathway_ridge','published_half')]:
        forecasts['without_'+missing] = (forecasts[first]+forecasts[second])/2
    output.mkdir(parents=True,exist_ok=True)
    bank = output/'forecast.npz'
    np.savez_compressed(bank, ids=np.asarray(ids), drugs=np.asarray(DRUGS), methods=list(forecasts),
                        forecasts=np.stack(list(forecasts.values())),source_ids=auc.index.to_numpy(int),
                        source_auc=y,source_folds=fold,oof_methods=list(oof),oof=np.stack(list(oof.values())))
    materials=['GSE194249_PDPCOs_FPKM.txt.gz','tiriac-s1.xlsx','tiriac-s4.xlsx','tiriac-s5.xlsx','tiriac_gdc_manifest.csv']
    receipt=dict(file=bank.name,sha256=digest(bank),source_sha256={k:digest(source/k) for k in materials},
                 pilot_roster_sha256=digest(pilotseal),source_patients=len(auc),source_drug_counts=auc.count().to_dict(),
                 target_ids=ids,drugs=DRUGS,protein_coding_genes=len(genes),signature_coverage=coverage,
                 rederived_signature_counts=counts,penalties=penalties,
                 mechanism_features={drug:[g for g in panel if g in train and train[g].std()>1e-8 and query[g].std()>1e-8]
                                     for drug,panel in zip(DRUGS,MECHANISM)},
                 source_exposure_warning='Original published lists use the source outcomes; OOF rederives each list.')
    (output/'seal.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['source','reference','pilotseal','output']:
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    freeze(args.source,args.reference,args.pilotseal,args.output)
