"""Issue a cross-laboratory 24 h forecast before opening the Yale endpoint columns."""
import argparse
import json
from pathlib import Path
import re
import warnings

import numpy as np
import openpyxl
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from protein_retention_forecast import kinetic
from repeat_p21_probability109_issue import checked
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast134 import protect

LINES = ('54','55')
PLATFORMS = ('Lumos','Ultra')
WEIGHTS = (0.,.25,.5,.75,1.)


def peptide_fractions(table, genes, aliases, light, heavy):
    # A backbone assigned to different genes anywhere in a file is ambiguous.
    # Do this before excluding missing isotope measurements from that sample.
    def resolve(label):
        symbols = {token.strip() for token in str(label).split(';') if token.strip()}
        if len(symbols) != 1:
            return None
        symbol, = symbols
        identities = set(aliases.get(symbol, [symbol]))
        return identities.pop() if len(identities) == 1 else None
    symbols = table['PG.Genes'].map({label:resolve(label) for label in table['PG.Genes'].dropna().unique()})
    rows = pd.DataFrame({'sequence':table['PEP.StrippedSequence'], 'gene':symbols.fillna('')})
    ownership = rows.drop_duplicates()
    eligible = ownership.loc[~ownership['sequence'].duplicated(keep=False) & ownership['gene'].isin(genes)]
    # Spectronaut uses text for entries filtered from the isotope-pair report.
    left = pd.to_numeric(table[light], errors='coerce')
    right = pd.to_numeric(table[heavy], errors='coerce')
    usable = left.gt(0) & right.gt(0) & np.isfinite(left + right)
    fractions = left[usable] / (left[usable] + right[usable])
    by_peptide = fractions.groupby(rows.loc[usable,'sequence']).median()
    by_gene = eligible.join(by_peptide.rename('fraction'),on='sequence').groupby('gene')['fraction'].median()
    return by_gene.reindex(genes).to_numpy(float)


def read_yale(root, stage, genes, aliases):
    annotation = root.parent/'2026-12-08-repeat-fibroblast-protein132/independent_prospects/yale_Annotation_file.xlsx'
    hours = (4,12) if stage == 'early' else (24,)
    samples = {}
    workbook = openpyxl.load_workbook(annotation,read_only=True,data_only=True)
    for name, description in workbook.active.values:
        match = re.fullmatch(r'Fibroblast #(54|55), pSILAC, (\d+)-hour labeling, (Thermo Fusion Lumos|timsTOF Ultra)',str(description))
        if match and int(match[2]) in hours:
            key = (match[1],int(match[2]),match[3].split()[-1])
            if key in samples:raise ValueError(f'Duplicate sample {key}')
            samples[key] = str(name).rstrip('\\')
    workbook.close()
    if len(samples) != len(LINES)*len(hours)*len(PLATFORMS):raise ValueError('Incomplete study annotation')
    values = np.full((len(genes),len(LINES),len(PLATFORMS),len(hours)),np.nan)
    provenance = {}
    for platform_index, platform in enumerate(PLATFORMS):
        report, = (root/'source').glob(f'*Fibroblast*{platform}*.tsv')
        columns = pd.read_csv(report,sep='\t',nrows=0).columns
        pairs = {}
        selected = ['PG.Genes','PEP.StrippedSequence']
        for line in LINES:
            for hour in hours:
                raw = samples[line,hour,platform]
                pair = [next(c for c in columns if c.endswith(f' {raw}.EG.Channel{channel}Quantity')) for channel in (1,2)]
                selected.extend(pair);pairs[line,hour] = pair
        # The input parser projects only explicitly allowed clocks. Bytes at
        # other clocks are never converted to values, printed or saved here.
        table = pd.read_csv(report,sep='\t',usecols=selected,low_memory=False)
        for i,line in enumerate(LINES):
            for j,hour in enumerate(hours):
                values[:,i,platform_index,j] = peptide_fractions(table, genes, aliases, *pairs[line,hour])
        provenance[platform] = dict(report=digest(report), columns=selected)
    return values, provenance


def features(early, latest, hour, bank, names):
    return np.column_stack((early,latest,early**6,latest**(24/hour),
                            kinetic(early,latest,hour,1,np.full(len(early),np.nan)),
                            bank[:,0],bank[:,names.index('native/padova')],
                            bank[:,names.index('native/direct/conventional/hist')],
                            np.isnan(early),np.isnan(latest)))


def estimators():
    return {
       'ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.)),
       'random_forest':RandomForestRegressor(n_estimators=128,min_samples_leaf=8,random_state=912,n_jobs=1),
       'extra_trees':ExtraTreesRegressor(n_estimators=128,min_samples_leaf=8,random_state=912,n_jobs=1),
       'histogram_boosting':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=12,random_state=912)}


def issue(root, backup, repo):
    receipt = root/'forecasts/issue.json'
    if receipt.exists() or (root/'held/measurement.npz').exists():raise ValueError('A Yale issue or endpoint already exists')
    primary = root.parent/'2026-12-08-repeat-fibroblast-protein132'
    original = primary/'forecasts.npz'
    with np.load(checked(original,'3a7b39ed8dddd75555e65f8ff671e3472169afb04764760d49134b3ca4e2d7fe')) as frozen:
        genes, bank, names = frozen['ids'],frozen['values'],frozen['names'].tolist()
    aliases = json.loads((root.parent/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['symbols']
    measurements, columns = read_yale(root,'early',genes,aliases)
    np.savez_compressed(root/'early/yale.npz',genes=genes,values=measurements)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);landmarks=np.nanmedian(measurements,axis=2)
    with np.load(root/'early/philadelphia.npz') as early, np.load(primary/'outcomes/philadelphia.npz') as target:
        np.testing.assert_array_equal(early['genes'],genes);np.testing.assert_array_equal(target['ids'],genes)
        first,last,outcome = early['h4'],early['h10'],target['measured'][:,0]
    development = np.isfinite(outcome)
    training_errors=[float(np.mean(abs(kinetic(first,last,10,w,bank[:,0])[development]-outcome[development]))) for w in WEIGHTS]
    chosen = WEIGHTS[int(np.argmin(training_errors))]
    trained = {}
    for name, model in estimators().items():
        fit = make_pipeline(SimpleImputer(strategy='median'),model)
        trained[name] = fit.fit(features(first,last,10,bank,names)[development],outcome[development])
    predictions = []
    for line_index in range(len(LINES)):
        early, latest = landmarks[:,line_index,:].T
        local = kinetic(early,latest,12,0,np.full(len(genes),np.nan))
        methods = {'nominee':kinetic(early,latest,12,chosen,bank[:,0])}
        for j,name in enumerate(names):
            methods['historical/'+name] = bank[:,j]
            methods['global_shift/'+name] = np.clip(bank[:,j]+np.nanmedian(local-bank[:,j]),0,1)
        methods['persistence'] = np.where(np.isfinite(latest),latest,np.where(np.isfinite(early),early,bank[:,0]))
        for w in WEIGHTS:
            if w != chosen:methods[f'rate_weight/{w}'] = kinetic(early,latest,12,w,bank[:,0])
        for name, fit in trained.items():
            methods[name] = np.clip(fit.predict(features(early,latest,12,bank,names)),0,1)
        predictions.append(np.column_stack(list(methods.values())))
    field = root/'forecasts/field.npz'
    np.savez_compressed(field,genes=genes,lines=np.array(LINES),methods=np.array(list(methods)),values=np.stack(predictions,axis=1))
    files = {'forecast/field.npz':field,'early/yale.npz':root/'early/yale.npz','early/development.npz':root/'early/philadelphia.npz',
             'source/development_24h.npz':primary/'outcomes/philadelphia.npz','source/historical.npz':original,
             'source/yale_annotation.xlsx':primary/'independent_prospects/yale_Annotation_file.xlsx',
             'repo/plan.md':repo/'docs/repeat_turnover_early_retention_yale_plan.md','repo/program.py':Path(__file__),'repo/test.py':repo/'tests/test_repeat_turnover_early_retention_yale.py'}
    info=dict(forecast=digest(field),genes=len(genes),methods=len(methods),lines=LINES,chosen_weight=chosen,
              development_errors=training_errors,weights=WEIGHTS,development_genes=int(development.sum()),yale_early_columns=columns,
              yale_early_available=np.isfinite(landmarks).sum(0).tolist(),numeric_yale_24h_columns_examined=0)
    detail=root/'forecasts/details.json';detail.write_text(json.dumps(info,indent=2)+'\n');files['forecast/details.json']=detail
    evidence=protect(root,backup,'early_retention_yale_issue',files)
    receipt.write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k!='yale_early_columns'}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('backup',type=Path);parser.add_argument('repo',type=Path)
    args=parser.parse_args()
    issue(args.root,args.backup,args.repo)
