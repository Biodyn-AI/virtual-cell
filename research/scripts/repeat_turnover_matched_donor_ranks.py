"""Compare the original protein forecasts on the same physically observed genes at both sites."""
import io
import json
from pathlib import Path
import sys

import numpy as np
from repeat_turnover_exact_donors import compare_donors


def common_panels(sites):
    supports = []
    for site in sites:
        genes, observed = site['genes'], np.isfinite(site['observed'])
        if len(set(genes)) != len(genes) or site['covered'].dtype != bool:
            raise ValueError('Require unique native gene identifiers and the original complex eligibility')
        covers = site['covered']
        supports.append(dict(observed=set(genes[observed.any(1)]), covered=set(genes[covers & observed.any(1)]),
                             every_sample=set(genes[observed.all(1)]), covered_every_sample=set(genes[covers & observed.all(1)])))
    return {key: sorted(supports[0][key] & supports[1][key]) for key in supports[0]}


def worker(stream):
    with np.load(stream, allow_pickle=False) as b:
        names, nominee = b['names'].tolist(), b['nominee'].item()
        outputs = {}
        for key in b['scopes'].tolist():
            rows = b['indices_' + key]
            outputs[key] = compare_donors(b['genes'][rows], b['forecasts'][rows], b['observed'][rows], names, nominee)
        return outputs


def review(root, adapter):
    from repeat_p21_barr_issue import remote
    from repeat_turnover_external_data import digest
    from repeat_turnover_sparse_source import save_json
    from scipy.stats import spearmanr

    original = root / 'controls/exact_donors'
    physical = json.loads((original / 'verified.json').read_text())
    here = Path(__file__).resolve()
    core = here.with_name('repeat_turnover_exact_donors.py')
    if physical['source'] != digest(core):
        raise ValueError('The original physical-sample analysis must be reproduced')
    sites = {}
    for name in ('swiss', 'dundee'):
        path = original / (name + '_packet.npz')
        if digest(path) != physical['sites'][name]['packet']:
            raise ValueError('A previously scored laboratory packet changed')
        with np.load(path) as b:
            sites[name] = {key: b[key] for key in b}
    panels = common_panels(list(sites.values()))
    # Load the same tested numerical module in memory on the small remote host.
    program = ("import sys, types\nm=types.ModuleType('repeat_turnover_exact_donors')\n"
               "sys.modules[m.__name__]=m\nexec(" + repr(core.read_text()) + ",m.__dict__)\n" + here.read_text())
    reports = {}
    for name, site in sites.items():
        lookup = {gene: idx for idx, gene in enumerate(site['genes'])}
        rows = {'indices_' + key: np.array([lookup[gene] for gene in genes]) for key, genes in panels.items()}
        stream = io.BytesIO()
        np.savez_compressed(stream, **site, scopes=list(panels), **rows)
        reports[name] = json.loads(remote(adapter, program, stream.getvalue()))
    pair = {}
    for key in panels:
        first, second = [reports[s][key]['original_method_mae'] for s in ('swiss', 'dundee')]
        methods = sorted(first)
        if set(second) != set(methods) or len(methods) != 81:
            raise ValueError('The matched field lost a competitor')
        ordered = [sorted(methods, key=errors.__getitem__) for errors in (first, second)]
        # An exact numerical tie shares the lower rank for each method, independent of naming order.
        rank = [{k: 1 + sum(errors[o] < errors[k] - 1e-12 for o in methods) for k in methods}
                for errors in (first, second)]
        correlation = spearmanr([first[m] for m in methods], [second[m] for m in methods]).statistic
        pair[key] = dict(method_count=len(methods), methods_error_spearman=float(correlation),
                         shared_top_ten=[m for m in methods if rank[0][m] <= 10 and rank[1][m] <= 10],
                         swiss_winner_rank_in_dundee={m: rank[1][m] for m in ordered[0] if rank[0][m] == 1},
                         dundee_winner_rank_in_swiss={m: rank[0][m] for m in ordered[1] if rank[1][m] == 1})
    save_json(original / 'matched_genes.json', dict(source=digest(here), fixed_samples=digest(original / 'verified.json'),
                                                    panels=panels, methods=pair, sites=reports))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        print(json.dumps(worker(io.BytesIO(sys.stdin.buffer.read())), allow_nan=False))
    else:
        review(Path(sys.argv[1]), Path(sys.argv[2]))
