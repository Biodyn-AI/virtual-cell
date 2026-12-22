"""Run the DrGee gene-essentiality algorithm offline on frozen organoid expression."""
import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def rank_correlations(query_genes, expression, aliases, reference):
    if len(set(query_genes)) != len(query_genes) or not np.isfinite(expression).all():
        raise ValueError('Each query needs one finite measurement per submitted gene')
    index = pd.DataFrame({'source': np.arange(len(query_genes)), 'alis': [g.upper() for g in query_genes]})
    mapped = index.merge(aliases[['alis', 'gene_symbol']], on='alis', how='inner')
    collapsed = pd.DataFrame(expression[:, mapped.source].T).groupby(mapped.gene_symbol.to_numpy()).mean()
    genes = sorted(set(reference.index) & set(collapsed.index))
    if not reference.index.is_unique or len(genes) < 3:
        raise ValueError('Invalid reference expression axis')
    columns = reference.columns
    query_ranks = collapsed.loc[genes].rank(method='min').to_numpy(float)
    selected = reference.loc[genes]
    correlations = np.empty((expression.shape[0], len(columns)))
    # The authors rank genes independently within each profile. Reference-column chunks
    # preserve the full gene axis while bounding the temporary rank matrix.
    for first in range(0, len(columns), 64):
        block = selected.iloc[:, first:first + 64].rank(method='min').to_numpy(float)
        complete = np.isfinite(block).all(axis=0)
        q = query_ranks - query_ranks.mean(axis=0)
        if complete.any():
            v = block[:, complete] - block[:, complete].mean(axis=0)
            correlations[:, first + np.flatnonzero(complete)] = (q.T @ v) / np.outer(np.linalg.norm(q, axis=0), np.linalg.norm(v, axis=0))
        for j in np.flatnonzero(~complete):
            use = np.isfinite(block[:, j]); v = block[use, j] - block[use, j].mean()
            subset = query_ranks[use] - query_ranks[use].mean(axis=0)
            correlations[:, first + j] = (subset.T @ v) / (np.linalg.norm(subset, axis=0) * np.linalg.norm(v))
    return correlations, np.array(genes)


def weighted_table(table, neighbors, weights, output_genes):
    values = table.reindex(index=neighbors, columns=output_genes).to_numpy(float)
    forecast = np.nansum(values * weights[:, None], axis=0) / weights.sum()
    # DrGee's numerator skips single missing measurements but its denominator includes
    # all 44 weights; a completely missing gene remains undefined.
    forecast[~np.isfinite(values).any(axis=0)] = np.nan
    return forecast


def author_functions(path):
    # The published Django module initializes unrelated web services. Execute only the
    # two reviewed pure function definitions, directly from the archived release.
    tree = ast.parse(path.read_text())
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('merge_user_exp', 'calcu_ess_num')]
    if len(definitions) != 2 or hashlib.sha256(path.read_bytes()).hexdigest() != 'c95e842b15284a8db728258548e4533073be4ff3080e67e5fc1377034bece812':
        raise ValueError('DrGee implementation differs from the publication archive')
    namespace = {'np': np, 'pd': pd, 'pearsonr': pearsonr}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['merge_user_exp'], namespace['calcu_ess_num']


def run(source, query, output):
    output.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((source / 'verified-references.json').read_text())
    for name, receipt in manifest.items():
        if hashlib.sha256((source / (name + '.csv')).read_bytes()).hexdigest() != receipt['sha256']:
            raise ValueError('DrGee reference checksum changed: ' + name)
    prior_seal = output/'native-seal.json'
    if prior_seal.is_file():
        prior = json.loads(prior_seal.read_text())
        if (prior['reference_files'] != manifest or prior['query_sha256'] != hashlib.sha256(query.read_bytes()).hexdigest()
                or prior['views_sha256'] != hashlib.sha256((source/'views.py').read_bytes()).hexdigest()
                or prior['forecasts_sha256'] != hashlib.sha256((output/'native-forecasts.npz').read_bytes()).hexdigest()):
            raise ValueError('A previously sealed WEKE forecast or its inputs changed')
        return
    exp = pd.read_csv(source / 'exp.csv', index_col=0)
    ess = pd.read_csv(source / 'essential.csv', index_col=0)
    effects = pd.read_csv(source / 'gene_effect.csv', index_col=0)
    aliases = pd.read_csv(source / 'gene_alis.csv')
    with np.load(query) as a:
        query_genes = a['genes'].tolist(); query_ids = a['ids']
        if 'tpm' in a.files:
            # Standard RNA-only input uses the entire published reference and every
            # output gene admitted by the authors' expression-alias join.
            expression = a['tpm']; output_genes = None; known = None; excluded = set()
            reference_groups = ('original',)
        else:
            expression = a['rna']; output_genes = a['out_genes']
            excluded = set(a['excluded_models']); known = set(a['known_models'])
            reference_groups = ('original', 'donor_clean')
        if expression.shape != (len(query_ids),len(query_genes)) or len(set(query_ids)) != len(query_ids):
            raise ValueError('Each sample needs a distinct ID and one row of expression')
    correlations, readouts = rank_correlations(query_genes, expression, aliases, exp)
    output_genes = readouts if output_genes is None else output_genes[np.isin(output_genes, readouts)]
    output_genes = output_genes[np.isin(output_genes, ess.columns) & np.isin(output_genes, effects.columns)]
    original_overlap = sorted(excluded & set(ess.index)) if known is not None else None
    audit = dict(reference_files=manifest, query_sha256=hashlib.sha256(query.read_bytes()).hexdigest(),
                 source_models=len(ess.index), expression_models=len(exp.columns), expression_genes=len(exp), submitted_genes=len(query_genes),
                 matched_expression_genes=len(readouts), output_genes=len(output_genes), excluded_known_source_models=original_overlap,
                 source_models_without_current_patient=sorted(set(ess.index) - known) if known is not None else None, views_sha256=hashlib.sha256((source/'views.py').read_bytes()).hexdigest())
    literal_merge, literal_infer = author_functions(source / 'views.py')
    one = pd.DataFrame({'gene': query_genes, 'exp': expression[0]})
    ranks, original_cor, _ = literal_merge(one, aliases.copy(), exp.rename_axis('gene').reset_index())
    np.testing.assert_allclose(correlations[0], original_cor.reindex(exp.columns), atol=1e-10, rtol=0, equal_nan=True)
    forecasts = {}; neighbors = {}
    for group in reference_groups:
        available = ess.index if group == 'original' else ess.index[ess.index.isin(known - excluded)]
        ref = ess.loc[available]
        if len(available) < 44 or not ref.index.is_unique:
            raise ValueError('Insufficient uniquely identified source lines')
        probabilities = []; gene_effects = []; selected = []; similarities = []
        for row in correlations:
            cor = pd.Series(row, index=exp.columns).reindex(available)
            top = cor.sort_values(ascending=False).iloc[:44]
            if not np.isfinite(top).all() or abs(top.sum()) < 1e-12:
                raise ValueError('Top 44 reference correlations are invalid')
            selected.append(top.index.tolist()); similarities.append(top.to_numpy())
            probabilities.append(weighted_table(ref, top.index, top.to_numpy(), output_genes))
            gene_effects.append(weighted_table(effects, top.index, top.to_numpy(), output_genes))
        _, _, _, official = literal_infer(ref.copy(), original_cor, ranks)
        native = official.set_index('gene').Weighted_Mean.reindex(output_genes).to_numpy()
        np.testing.assert_allclose(probabilities[0], native, atol=1e-10, rtol=0, equal_nan=True)
        if group == 'donor_clean' and set(sum(selected, [])) & excluded:
            raise ValueError('Held model included among donor-clean neighbors')
        forecasts[group+'_p'] = np.asarray(probabilities); forecasts[group+'_effect'] = np.asarray(gene_effects)
        neighbors[group+'_ids'] = np.asarray(selected); neighbors[group+'_correlations'] = np.asarray(similarities)
        audit[group] = dict(available=len(available), literal_query=str(query_ids[0]),
                            max_literal_probability_difference=float(np.nanmax(np.abs(probabilities[0] - native))))
    path = output / 'native-forecasts.npz'
    np.savez_compressed(path, ids=query_ids, genes=output_genes, **forecasts, **neighbors)
    audit.update(forecasts_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), utc=datetime.now(timezone.utc).isoformat())
    (output/'native-seal.json').write_text(json.dumps(audit, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'query', 'output'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
