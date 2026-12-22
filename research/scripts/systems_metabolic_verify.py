"""Reconstruct the human source arrays independently and verify study 595."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from xml.parsers import expat

import numpy as np
import scipy
from scipy.io import loadmat
from scipy.sparse import csc_matrix

from vhcell.systems_metabolic import load_model, PINS, rule_genes


def evaluate_text(text, factors, maximum=False):
    """Direct infix evaluator. Each stack level is a list of alternative complexes."""
    if not text:
        return 1.
    stack = [[[]]]
    for token in ('('+text+')').replace('(', ' ( ').replace(')', ' ) ').split():
        if token == '(':
            stack.append([[]])
        elif token == ')':
            options = [min(terms) for terms in stack.pop()]
            stack[-1][-1].append(max(options) if maximum else math.fsum(options)/len(options))
        elif token == 'or':
            stack[-1].append([])
        elif token != 'and':
            stack[-1][-1].append(factors[token])
    return stack[0][0][0]


def read_sbml(stream):
    """Use Expat callbacks and raw qualified names, independent of ElementTree."""
    raw = {name: [] for name in ('reactions', 'metabolites', 'rules', 'lower', 'upper', 'chemistry')}
    genes, params, indices, triplets, groups = {}, {}, {}, [], []
    sign = None

    def start(tag, attrs):
        nonlocal sign
        if tag == 'parameter':
            params[attrs['id']] = float(attrs['value'])
        elif tag == 'species':
            indices[attrs['id']] = len(indices)
            raw['metabolites'].append(attrs['id'][2:])
            charge = int(attrs['fbc:charge']) if 'fbc:charge' in attrs else None
            raw['chemistry'].append((attrs.get('fbc:chemicalFormula', ''), charge))
        elif tag == 'reaction':
            raw['reactions'].append(attrs['id'][2:])
            for bound in ('lower', 'upper'):
                raw[bound].append(params[attrs['fbc:'+bound+'FluxBound']])
            groups.append([])
        elif tag in ('listOfReactants', 'listOfProducts'):
            sign = -1. if tag == 'listOfReactants' else 1.
        elif tag == 'speciesReference':
            triplets.append((indices[attrs['species']], len(raw['reactions'])-1,
                             sign*float(attrs['stoichiometry'])))
        elif tag == 'fbc:geneProduct':
            genes[attrs['fbc:id'][2:]] = attrs['fbc:name']
        elif tag in ('fbc:and', 'fbc:or'):
            groups.append([])
        elif tag == 'fbc:geneProductRef':
            groups[-1].append(attrs['fbc:geneProduct'][2:])

    def end(tag):
        if tag in ('fbc:and', 'fbc:or'):
            children = groups.pop()
            groups[-1].append('('+(' '+tag[4:]+' ').join(children)+')')
        elif tag == 'reaction':
            raw['rules'].append(''.join(groups.pop()))

    reader = expat.ParserCreate()
    reader.StartElementHandler = start
    reader.EndElementHandler = end
    reader.ParseFile(stream)
    row, col, value = zip(*triplets)
    raw['matrix'] = csc_matrix((value, (row, col)), shape=(len(indices), len(raw['rules'])))
    raw['genes'] = genes
    return raw


def read_regp(directory):
    name = 'GP_model_20perc_bounds'
    source = loadmat(directory/'mcf10a_regp20.mat', squeeze_me=True, struct_as_record=False,
                     variable_names=[name])[name]
    with (directory/'human1_genes.tsv').open(encoding='utf-8') as stream:
        if next(stream).split('\t')[4] != 'geneSymbols':
            raise ValueError('Wrong annotation column')
        table = [line.split('\t') for line in stream]
    symbols = {row[0].strip('"'): row[4].strip('"') for row in table}
    if len(symbols) != len(table) or np.any(source.b):
        raise ValueError('Invalid gene mapping or nonzero balance RHS')
    return dict(matrix=csc_matrix(source.S), genes={g: symbols[g] for g in source.genes},
                reactions=source.rxns.tolist(), metabolites=source.mets.tolist(),
                rules=[r if isinstance(r, str) else '' for r in source.grRules],
                chemistry=list(zip(source.metFormulas, source.metCharges, strict=True)),
                lower=source.lb, upper=source.ub)


def check_flux(matrix, lower, upper, flux):
    """Reaccumulate each metabolite in extended precision from the source matrix."""
    if flux.shape != (matrix.shape[1],) or not np.isfinite(flux).all():
        raise ArithmeticError('Nonfinite or misaligned witness')
    rows = matrix.tocsr()
    terms = rows.data*flux[rows.indices]
    residual = max(abs(math.fsum(terms[a:b])) for a, b in zip(rows.indptr, rows.indptr[1:]))
    violation = max(max(0., lo-v, v-hi) for lo, v, hi in zip(lower, flux, upper, strict=True))
    if max(residual, violation) > 1e-7:
        raise ArithmeticError('Mass balance or bound verification failed')
    return residual, float(violation)


def chemical_audit(matrix, chemistry):
    """Check elemental conservation and charge for complete two-sided CHNOPS equations."""
    composition = np.full((len(chemistry), 7), np.nan)
    for i, (formula, charge) in enumerate(chemistry):
        if (isinstance(formula, str) and re.fullmatch(r'(?:[CHNOPS][0-9]*)+', formula)
                and charge is not None and np.isfinite(charge)):
            composition[i] = 0.
            for atom, count in re.findall(r'([CHNOPS])([0-9]*)', formula):
                composition[i, 'CHNOPS'.index(atom)] += int(count or 1)
            composition[i, -1] = charge
    residuals = matrix.T @ composition
    counts = Counter()
    for r, (a, b) in enumerate(zip(matrix.indptr, matrix.indptr[1:])):
        values = matrix.data[a:b]
        if not (np.any(values > 0) and np.any(values < 0)):
            counts['one_sided'] += 1
        elif not np.isfinite(residuals[r]).all():
            counts['incomplete_or_non_CHNOPS'] += 1
        elif np.abs(residuals[r]).max() > 1.e-8:
            counts['flagged'] += 1
        else:
            counts['balanced'] += 1
    return dict(counts)


def verify(directory, context, output):
    model = load_model(directory, context=context)
    if context == 'human':
        with (directory/'human2.xml').open('rb') as stream:
            raw = read_sbml(stream)
    else:
        raw = read_regp(directory)
    if (model.reaction_ids != tuple(raw['reactions']) or model.metabolite_ids != tuple(raw['metabolites'])
            or model.gene_symbols != raw['genes'] or (model.S != raw['matrix']).nnz
            or not np.array_equal(model.lower, raw['lower']) or not np.array_equal(model.upper, raw['upper'])):
        raise ArithmeticError('Network reconstruction mismatch')
    for text, tree in zip(raw['rules'], model.rules, strict=True):
        if re.findall(r'ENSG[0-9]{11}', text) != list(rule_genes(tree)):
            raise ArithmeticError('GPR identity or order mismatch')

    shifts = {symbol: .25 if hashlib.sha256(symbol.encode()).digest()[0] % 2 else -.25
              for symbol in sorted(model.symbols)}
    by_gene = {g: 2.**shifts[symbol] for g, symbol in raw['genes'].items()}
    capacity = model.capacity_folds(shifts)
    alternate = model.capacity_folds(shifts, alternative='max')
    constant = model.capacity_folds({})
    uniform = model.capacity_folds(dict.fromkeys(shifts, 1.))
    np.testing.assert_array_equal(constant, np.ones_like(constant))
    np.testing.assert_array_equal(uniform, [2. if text else 1. for text in raw['rules']])
    # Distinct probe factors catch swaps that the two-valued sign pattern can miss.
    probe = {symbol: i/len(shifts)-.5 for i, symbol in enumerate(shifts)}
    probe_factors = {g: 2.**probe[s] for g, s in raw['genes'].items()}
    worst = 0.
    for factors, expected, maximum in ((by_gene, capacity, False), (by_gene, alternate, True),
                                       (probe_factors, model.capacity_folds(probe), False)):
        oracle = [evaluate_text(rule, factors, maximum) for rule in raw['rules']]
        worst = max(worst, float(np.max(np.abs(expected-oracle))))
    if worst > 1.e-12 or not np.any(abs(capacity-constant) > 1.e-12):
        raise ArithmeticError('Invalid capacity response')

    witnesses, checks = {}, {}
    for solver in ('highs-ds', 'highs-ipm'):
        flux = model.feasible_flux(method=solver)
        residual, violation = check_flux(raw['matrix'], raw['lower'], raw['upper'], flux)
        count = int((abs(flux) > 1.e-8).sum())
        if not count and context == 'mcf10a':
            raise ArithmeticError('REGP20 must have nonzero exchanges')
        witnesses[solver] = flux
        checks[solver] = dict(balance_max=residual, bound_max=violation, nonzero=count)
    path = output/(context+'.npz')
    with path.open('xb') as stream:
        np.savez_compressed(stream, reactions=model.reaction_ids, symbols=list(shifts),
                            input_log2=list(shifts.values()), mean=capacity, max=alternate,
                            constant=constant, uniform=uniform, **witnesses)
    counts = Counter('none' if not r else 'mixed' if 'and' in r and 'or' in r else
                     'complex' if 'and' in r else 'alternatives' if 'or' in r else 'single'
                     for r in raw['rules'])
    return dict(metabolites=model.S.shape[0], reactions=model.S.shape[1], coefficients=model.S.nnz,
                unique_symbols=len(model.symbols), gene_rules=dict(counts),
                chemistry=chemical_audit(raw['matrix'], raw['chemistry']),
                mandatory_fluxes=int(np.sum((model.lower > 0) | (model.upper < 0))),
                witnesses=checks, witness_difference_max=float(np.max(abs(witnesses['highs-ds']-
                                                                          witnesses['highs-ipm']))),
                control=dict(capacity_above=int(np.sum(capacity > 1.+1.e-12)),
                             capacity_below=int(np.sum(capacity < 1.-1.e-12)),
                             alternative_differs=int(np.sum(abs(capacity-alternate) > 1.e-12)),
                             constant_changed=int(np.sum(constant != 1.)),
                             uniform_doubled=int(np.sum(uniform == 2.)), independent_gap=worst),
                witness_archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest()), raw['genes']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(study=595, scope='Historical reconstruction and synthetic software checks',
                  python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                  sha256=PINS, objective='all coefficients zero')
    report['mcf10a'], first = verify(args.sources, 'mcf10a', args.output)
    report['human'], second = verify(args.sources, 'human', args.output)
    common = set(first) & set(second)
    if any(first[g] != second[g] for g in common):
        raise ArithmeticError('Conflicting labels for shared Ensembl identifiers')
    report['shared_ids'] = len(common)
    report['context_specific_ids_for_shared_symbols'] = {
        first[g]: [g, k] for g in sorted(set(first)-common) for k in sorted(set(second)-common)
        if first[g] == second[k]}
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output/'report.json').write_text(text+'\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
