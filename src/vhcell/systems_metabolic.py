"""Pinned human stoichiometry and a relative protein-to-capacity bridge.

The measured exchange constraints in REGP20 and the numerical bounds supplied by
Human2 are retained intact. Neither source supplies enzyme turnover constants.
"""
import ast
from collections.abc import Mapping
import csv
from dataclasses import dataclass
import hashlib
import math
from numbers import Real
from pathlib import Path
import re
import warnings
from xml.etree import ElementTree as ET

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csc_matrix


PINS = {
    'human2.xml': 'dc0efd8009a8b680bde7040440f2e3592027dd118833445092ebd8d7bc425ddf',
    'human1_genes.tsv': 'fbba40f4e1399862da99b27c20fe98d6d3eae7ebb9804aaec9dd4483b4e3a756',
    'mcf10a_regp20.mat': '308b9acab0fe921be614d65a88aeba3cd15a71e799c45ca36592727ec6e5587b',
}
CORE = '{http://www.sbml.org/sbml/level3/version1/core}'
FBC = '{http://www.sbml.org/sbml/level3/version1/fbc/version2}'
GENE = re.compile(r'ENSG[0-9]{11}')


def _checked(directory, name):
    path = Path(directory)/name
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != PINS[name]:
            raise ValueError(f'Unexpected SHA-256 for {name}')
    return path


def parse_rule(text):
    """Parse REGP Ensembl expressions as nested operators and leaves, never as code."""
    text = text.strip()
    if not text:
        return None
    if re.sub(r'ENSG[0-9]{11}|\band\b|\bor\b|[()\s]', '', text):
        raise ValueError('Invalid REGP gene expression')

    def convert(node):
        if isinstance(node, ast.Name) and GENE.fullmatch(node.id):
            return node.id
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            op = 'and' if isinstance(node.op, ast.And) else 'or'
            return op, tuple(convert(child) for child in node.values)
        raise ValueError('Expected an Ensembl identifier or boolean operator')

    try:
        return convert(ast.parse(text, mode='eval').body)
    except SyntaxError as exc:
        raise ValueError('Malformed REGP gene expression') from exc


def _xml_rule(node):
    """Translate a Human2 FBC v2 geneProductAssociation child."""
    if node.tag == FBC+'geneProductRef' and not len(node):
        gene = node.attrib[FBC+'geneProduct'].removeprefix('G_')
        if GENE.fullmatch(gene):
            return gene
    if node.tag in (FBC+'and', FBC+'or') and len(node) >= 2:
        return node.tag.removeprefix(FBC), tuple(_xml_rule(child) for child in node)
    raise ValueError('Unsupported FBC gene rule')


def rule_genes(rule):
    """Yield every Ensembl leaf in source order, including repeated subunits."""
    if isinstance(rule, str):
        yield rule
    elif rule is not None:
        op, children = rule
        if op not in ('and', 'or') or len(children) < 2 or None in children:
            raise ValueError('Invalid gene rule node')
        for child in children:
            yield from rule_genes(child)


def _capacity(rule, factors, alternative):
    if rule is None:
        return 1.
    if isinstance(rule, str):
        return factors[rule]
    op, children = rule
    values = [_capacity(child, factors, alternative) for child in children]
    if op == 'and':
        return min(values)
    peak = max(values)
    if alternative == 'max':
        return peak
    # Average on the linear scale without risking overflow in the sum.
    return peak * (math.fsum(v/peak for v in values)/len(values))


@dataclass(frozen=True)
class MetabolicModel:
    """Metabolite rows and reaction columns in the original human model order."""
    S: csc_matrix
    reaction_ids: tuple
    metabolite_ids: tuple
    lower: np.ndarray
    upper: np.ndarray
    gene_symbols: dict
    rules: tuple

    def __post_init__(self):
        m, n = self.S.shape
        if (len(self.reaction_ids) != n or len(set(self.reaction_ids)) != n
                or len(self.metabolite_ids) != m or len(set(self.metabolite_ids)) != m
                or self.lower.shape != (n,) or self.upper.shape != (n,)
                or len(self.rules) != n or np.any(self.lower > self.upper)
                or not all(np.isfinite(v).all() for v in (self.S.data, self.lower, self.upper))):
            raise ValueError('Malformed stoichiometry, identifiers or bounds')
        if (len(self.symbols) != len(self.gene_symbols) or not all(self.symbols)
                or any(gene not in self.gene_symbols for r in self.rules for gene in rule_genes(r))):
            raise ValueError('Missing or ambiguous gene annotation')

    @property
    def symbols(self):
        return frozenset(self.gene_symbols.values())

    def capacity_folds(self, log2_changes, *, alternative='mean'):
        """One relative capacity index per reaction for a single time point.

        Accept exact case-sensitive protein gene symbols. Missing genes default
        to baseline. Check set(log2_changes) - model.symbols for unused inputs.
        No inferred isoform allocation or subsequent change to exchange bounds.
        """
        if not isinstance(log2_changes, Mapping) or alternative not in ('mean', 'max'):
            raise ValueError('Require a symbol mapping and a supported alternative rule')
        by_symbol = {}
        for name, value in log2_changes.items():
            if (not isinstance(name, str) or not name or not isinstance(value, Real)
                    or isinstance(value, bool) or not -1075 < value < 1024):
                raise ValueError('Require exact gene symbols and representable log2 changes')
            by_symbol[name] = math.exp2(value)
        factors = {gene: by_symbol.get(symbol, 1.) for gene, symbol in self.gene_symbols.items()}
        return np.fromiter((_capacity(r, factors, alternative) for r in self.rules),
                           dtype=np.float64, count=len(self.rules))

    def balance_error(self, flux):
        """Maximum absolute steady-state residual and worst bound violation."""
        flux = np.asarray(flux, dtype=float)
        if flux.shape != self.lower.shape or not np.isfinite(flux).all():
            raise ValueError('Require a finite, reaction-aligned flux vector')
        return (float(np.max(np.abs(self.S @ flux))),
                float(max(0., np.max(self.lower-flux), np.max(flux-self.upper))))

    def feasible_flux(self, *, method='highs-ds'):
        """Check feasibility with an identically zero objective. The witness is nonunique."""
        with warnings.catch_warnings():
            # SciPy forwards the native HiGHS thread option with this warning.
            warnings.filterwarnings('ignore', 'Unrecognized options detected.*threads',
                                    category=OptimizeWarning)
            fit = linprog(np.zeros(self.S.shape[1]), A_eq=self.S, b_eq=np.zeros(self.S.shape[0]),
                          bounds=np.column_stack((self.lower, self.upper)), method=method,
                          options={'threads': 1, 'primal_feasibility_tolerance': 1e-9,
                                   'dual_feasibility_tolerance': 1e-9})
        if not fit.success or max(self.balance_error(fit.x)) > 1e-7:
            raise ArithmeticError(f'No verified steady-state witness. Solver status {fit.status}')
        return fit.x


def _regp(directory):
    path = _checked(directory, 'mcf10a_regp20.mat')
    with _checked(directory, 'human1_genes.tsv').open(encoding='utf-8', newline='') as stream:
        symbols = {row['genes']: row['geneSymbols'] for row in csv.DictReader(stream, delimiter='\t')}
    name = 'GP_model_20perc_bounds'
    model = loadmat(path, variable_names=[name], simplify_cells=True)[name]
    genes = tuple(model['genes'])
    if (model['version'] != '1.12.0' or np.any(model['b']) or len(set(genes)) != len(genes)
            or model['S'].shape != (4799, 6662) or len(genes) != 1673):
        raise ValueError('Unexpected REGP model metadata')
    membership = model['rxnGeneMat'].tocsr()
    rules = []
    for i, raw in enumerate(model['grRules']):
        if isinstance(raw, np.ndarray) and not raw.size:
            raw = ''
        rule = parse_rule(raw)
        indices = membership.indices[membership.indptr[i]:membership.indptr[i+1]]
        if set(rule_genes(rule)) != {genes[j] for j in indices}:
            raise ValueError(f'Gene membership mismatch in reaction {i}')
        rules.append(rule)
    return MetabolicModel(csc_matrix(model['S']), tuple(model['rxns']), tuple(model['mets']),
                          model['lb'], model['ub'], {g: symbols[g] for g in genes}, tuple(rules))


def _human2(directory):
    # Release each species and reaction as soon as its annotations have been read.
    metabolites, limits, symbols = {}, {}, {}
    reactions, rules, lower, upper = [], [], [], []
    rows, columns, coefficients = [], [], []
    for _, node in ET.iterparse(_checked(directory, 'human2.xml')):
        fields = node.attrib
        if node.tag == CORE+'species':
            if fields['boundaryCondition'] != 'false':
                raise ValueError('Unsupported boundary metabolite')
            metabolites[fields['id']] = len(metabolites)
        elif node.tag == CORE+'parameter':
            limits[fields['id']] = float(fields['value'])
        elif node.tag == CORE+'reaction':
            for side, sign in (('listOfReactants', -1.), ('listOfProducts', 1.)):
                for item in node.findall(CORE+side+'/'+CORE+'speciesReference'):
                    rows.append(metabolites[item.attrib['species']])
                    columns.append(len(reactions))
                    coefficients.append(sign*float(item.attrib['stoichiometry']))
            reactions.append(fields['id'].removeprefix('R_'))
            lower.append(limits[fields[FBC+'lowerFluxBound']])
            upper.append(limits[fields[FBC+'upperFluxBound']])
            section = node.find(FBC+'geneProductAssociation')
            if section is not None and len(section) != 1:
                raise ValueError('Expected exactly one FBC association')
            rules.append(None if section is None else _xml_rule(section[0]))
        elif node.tag == FBC+'geneProduct':
            symbols[fields[FBC+'id'].removeprefix('G_')] = fields[FBC+'name']
        else:
            continue
        node.clear()
    if (len(metabolites), len(reactions), len(symbols)) != (8374, 12748, 2870):
        raise ValueError('Unexpected Human2 dimensions')
    matrix = csc_matrix((coefficients, (rows, columns)), shape=(len(metabolites), len(reactions)))
    matrix.eliminate_zeros()
    return MetabolicModel(matrix, tuple(reactions), tuple(m.removeprefix('M_') for m in metabolites),
                          np.asarray(lower), np.asarray(upper), symbols, tuple(rules))


def load_model(source_dir, context='mcf10a'):
    """Load the authenticated REGP20 context or generic Human2 network offline."""
    if context == 'mcf10a':
        return _regp(source_dir)
    if context == 'human':
        return _human2(source_dir)
    raise ValueError('Choose mcf10a or human')
