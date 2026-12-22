"""Recompare student forecasts in the four previously scored 16-reference cohorts."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_capture_evaluate as capture
from scripts import repeat_mentor_learning as mentor
from scripts import repeat_neighbor_evaluate as neighbor
from scripts import repeat_short_replication as original
from scripts.repeat_channel_evaluate import save
from scripts.repeat_joint_evaluate import report_file
from scripts.repeat_panel_holdout import digest
from scripts.repeat_short_issue import read
from scripts.repeat_short_packets import signed, stage
from scripts.repeat_sparse_score import read_panel
from scripts.repeat_surface_score import GRID, WIDTHS, envelope


CONTROLS = mentor.INDIVIDUALS
OTHER = {'capture': capture, 'neighbor': neighbor}
INDIVIDUALS = CONTROLS + ['mentor'] + [name + '_' + k for name, module in OTHER.items()
                                       for k in module.INDIVIDUALS]
MIXES = ['mean', 'minimax']
WEIGHTS = {'': .5, '25:': .25, '75:': .75}


def combine(students, reliability, stress, local):
    if (set(students) != set(CONTROLS) or set(stress) != set(capture.INDIVIDUALS)
            or set(local) != set(neighbor.INDIVIDUALS)):
        raise ValueError('Different student or earlier forecast roster')
    nominee = .4 * students['soft'] + .35 * students['hard'] + .25 * reliability
    return np.stack([*(students[k] for k in CONTROLS), nominee,
                     *(stress[k] for k in capture.INDIVIDUALS), *(local[k] for k in neighbor.INDIVIDUALS)])


def mixtures(spec, names, bank):
    """Deploy the same precomputed study 215 coefficients at every site."""
    weights = np.array([spec['deploy'][k] for k in MIXES], dtype=float)
    if (weights.shape != (2, len(spec['names'])) or weights.min() < 0
            or not np.allclose(weights.sum(1), 1., atol=1e-10, rtol=0.)):
        raise ValueError('Invalid mixture weights')
    return np.einsum('ij,jntg->intg', weights, bank[[names.index(k) for k in spec['names']]])


def singles(protocol):
    names = original.METHODS[protocol]
    return names[:{215: 75, 218: 79}[protocol]] + names[-1:]


def methods(old):
    names = CONTROLS + old + INDIVIDUALS[7:] + MIXES
    return CONTROLS + [prefix + k + '+' + other for prefix in WEIGHTS for i, k in enumerate(CONTROLS)
                       for other in names[i+1:]] + ['mentor']


def score(cdf, old, bank, mix, y):
    if (cdf.shape != (len(INDIVIDUALS), *y.shape, len(WIDTHS)) or cdf.dtype != np.float32
            or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5)):
        raise ValueError('Invalid student or earlier forecast')
    # Each new pair has at least one student. Compute only those cross terms
    # and keep one marker in memory instead of materializing all blends.
    n = len(cdf) - 1 + len(old) + len(mix)
    i, j = np.triu_indices(6, 1, n)
    marker, singles = [], []
    for k in range(y.shape[1]):
        error = np.concatenate([cdf[:6, :, k], bank[:, :, k], cdf[7:, :, k],
                                mix[:, :, k], cdf[6:7, :, k]], dtype=float)
        error -= y[:, k, None] <= GRID[:-1]
        error *= np.sqrt(WIDTHS)
        matrix = error.reshape(n + 1, -1)
        single = np.einsum('ij,ij->i', matrix, matrix) / len(y)
        cross = (matrix[:6] @ matrix[:-1].T)[i, j] / len(y)
        pairs = [w*w*single[i] + (1-w)**2*single[j] + 2*w*(1-w)*cross for w in WEIGHTS.values()]
        marker.append(np.r_[single[:6], *pairs, single[-1]])
        singles.append(single)
    singles = np.asarray(singles)
    return methods(old), np.asarray(marker).T, singles[:, 6:6+len(old)], singles[:, -3:-1].mean(0)


def assess(site, protocol, prior, row, history, draws=16384):
    old, names, donors = singles(protocol), row['methods'], row['donors']
    if (donors != prior['donors'] or prior['methods'] != original.METHODS[protocol]
            or names != methods(old)):
        raise ValueError('Changed method or participant order')
    previous = ['prior:' + k for k in prior['methods']]
    blocks = [prior['scores']]
    if protocol == 215:
        split = history['split']['sites'][site]
        if split['donors'] != donors or len(history['split']['methods']) != 288:
            raise ValueError('Different split table')
        previous.extend('split:' + k for k in history['split']['methods'])
        blocks.append(split['scores'])
        if not np.allclose(row['mixtures'], history['mixtures']['sites'][site]['mixtures'],
                           atol=2e-12, rtol=0.):
            raise ValueError('Different 216 losses')
    direct = ['prior:' + k for k in old]
    for label, module in OTHER.items():
        archive = history[label]
        if protocol == 215:
            saved = archive['sites'][site]
            if saved['donors'] != donors or not np.allclose(row[label], saved['scores'], rtol=0., atol=1e-7):
                raise ValueError('Different earlier transfer scores or participant order')
        previous.extend(label + ':' + k for k in archive['methods'])
        blocks.append(row[label])
        direct.extend(label + ':' + k for k in module.INDIVIDUALS)
    previous.extend(MIXES)
    labels = previous + names
    field = np.column_stack((*blocks, row['mixtures'], row['scores']))
    index = {k: i for i, k in enumerate(labels)}
    if (len(index) != len(labels) or len(previous) != {215: 8795, 218: 9429}[protocol]
            or field.shape != (len(donors), len(labels)) or not np.isfinite(field).all() or field.min() < 0):
        raise ValueError('Inconsistent comparison field')

    def compare(matrix, keys):
        return envelope(matrix, keys, len(keys) - 1, draws, seed=219, two_sites=True)

    def select(keys, display=None):
        return compare(field[:, [index[k] for k in keys]], display or keys)

    public = original.columns(original.short.PREFIX + ['mentor'])[:-1]
    stats = dict(field=compare(field, labels), previous=select(previous + ['mentor']),
                 single=select(CONTROLS + direct + MIXES + ['mentor'],
                               CONTROLS + old + INDIVIDUALS[7:] + MIXES + ['mentor']),
                 conventional=select(['prior:' + k for k in public] + ['mentor'], public + ['mentor']),
                 reliability=select(['prior:reliability', 'mentor'], ['reliability', 'mentor']))
    for key in CONTROLS:
        stats[key] = select([key, 'mentor'])
    for prefix in ('stable_', 'spectrum_', ''):
        stats[prefix + 'paired'] = select([prefix + 'hard', prefix + 'soft'])
    return stats


def verify(root, protocol, rows, receipts, scores_sha):
    for label in ('issued', 'scored'):
        if json.loads((root / (label + '.json')).read_bytes()) != receipts[label]:
            raise ValueError('Different historical release')
    issued, scored = stage(root, 'issued'), stage(root, 'scored')
    auth = json.loads(signed(root, 'authorized.json', scored).read_bytes())
    replay = json.loads(signed(root, 'replay.json', scored).read_bytes())
    names = singles(protocol)
    if (replay['score_sha256'] != scores_sha or replay['protocol'] != protocol
            or replay['nominee'] != names[-1] or replay['sites'].keys() != rows.keys()):
        raise ValueError('Different outcome replay')
    banks = {}
    for site, prior in rows.items():
        key = site + '_bank.json'
        bank = json.loads(signed(root, key, issued).read_bytes())
        audit = replay['sites'][site]
        if (issued[key] != auth['banks'][site] or issued[key] != audit['bank_sha256']
                or audit['score_sha256'] != scores_sha or bank['nominee'] != names[-1]
                or names != bank['methods'] or sorted(bank['entries']) != prior['donors']):
            raise ValueError('Different historical bank or roster')
        banks[site] = bank
    return banks, issued, scored


def participant(models, sample, old, bank, y, spec, history, expected):
    cdf = combine(mentor.predict(models['mentor'], sample), bank[old.index('reliability')],
                  capture.predict(models['capture'], sample), neighbor.predict(models['neighbor'], sample))
    mix = mixtures(spec, old, bank)
    _, marker, historical, mixture_losses = score(cdf, old, bank, mix, y)
    if historical.shape != expected.shape or not np.allclose(historical, expected, atol=2e-12, rtol=0.):
        raise ValueError('Different original marker scores')
    scores = dict(marker_losses=marker, scores=marker.mean(1), mixtures=mixture_losses)
    for label, module in OTHER.items():
        indices = [INDIVIDUALS.index(label + '_' + k) for k in module.INDIVIDUALS]
        names, scores[label], _ = module.score(cdf[indices], y)
        if names != history[label]['methods']:
            raise ValueError('Different historical transfer methods')
    return cdf, scores


def load(folder):
    models, history, verified = {}, {}, {}
    models['mentor'], hashes = mentor.load(folder)
    for name in ('split', *OTHER, 'mixtures'):
        source, recovery = ('short_mixtures', 'short') if name == 'mixtures' else (name + '_transfer', name)
        history[name], verified[f'results/repeat_{source}.json.gz'] = report_file(source, recovery)
    for name, module in OTHER.items():
        receipt = json.loads(Path(f'results/repeat_{name}_recovery.json').read_bytes())
        models[name], checksums = module.load(Path(receipt['working']))
        if checksums != history[name]['hashes'] or history[name]['individuals'] != module.INDIVIDUALS:
            raise ValueError('Different earlier transfer models')
        hashes.update(checksums)
    path = Path('results/repeat_minimax_fit.json')
    receipt = json.loads(Path('results/repeat_minimax_recovery.json').read_bytes())
    verified[str(path)] = digest(path)
    if verified[str(path)] != receipt['outputs_sha256'][str(path)]:
        raise ValueError('Different supplementary weight file')
    spec = json.loads(path.read_bytes())['215']
    if len(set(spec['names'])) != 25 or not set(spec['names']) <= set(original.short.SHORT[:-1]):
        raise ValueError('Unexpected mixture models')
    return models, hashes, history, spec, verified


def run(folder, short, reduced):
    models, hashes, history, spec, verified = load(folder)
    directory = folder / 'forecasts'
    directory.mkdir(exist_ok=True)
    report = dict(individuals=INDIVIDUALS, nominee='mentor', hashes=hashes, verified=verified,
                  markers=list(original.TARGETS), grid=GRID.tolist(), reference_cells=16,
                  query_cells=768, forecasts={}, sites={},
                  scope='Retrospective student comparison on previously scored participants.')
    for protocol, stem, root in ((215, 'short', short), (218, 'reduced', reduced)):
        rows, checksums = original.load(protocol)
        verified.update(checksums)
        recovery = json.loads(Path(f'results/repeat_{stem}_recovery.json').read_bytes())
        sha = checksums[f'results/repeat_{stem}_scores.json.gz']
        if protocol == 215 and (history['mixtures']['parent_scores_sha256'] != sha
                                or any(history[k]['short'] != sha for k in OTHER)):
            raise ValueError('Different short study used by earlier transfers')
        banks, issued, scored = verify(root, protocol, rows, recovery['stages'], sha)
        old = singles(protocol)
        for site in original.SIZES[protocol]:
            prior = rows[site]
            row = dict(methods=methods(old), donors=[])
            columns = [prior['methods'].index(k) for k in old]
            for i, key in enumerate(prior['donors']):
                filename = key + '.npz'
                path = signed(root, 'calibration/' + filename, issued)
                signed(root, 'final/' + filename, issued)
                signed(root, 'outcomes/' + filename, scored)
                sample = read(path)
                # Both studies issued the same 16-reference packet format.
                bank, y = read_panel(root, path, banks[site], protocol=215)
                expected = np.asarray(prior['marker_scores'][i])[:, columns]
                cdf, scores = participant(models, sample, old, bank, y, spec, history, expected)
                report['forecasts'][key] = save(directory / filename, cdf, sample['ids'])
                row['donors'].append(key)
                for label, values in scores.items():
                    row.setdefault(label, []).append(values.tolist())
                del cdf, bank
                print(site, i + 1, flush=True)
            row['contrasts'] = assess(site, protocol, prior, row, history)
            report['sites'][site] = row
            print(site, {k: round(v['percent'], 4) for k, v in row['contrasts'].items()}, flush=True)
    if {p.stem for p in directory.glob('*.npz')} != report['forecasts'].keys():
        raise ValueError('Unexpected forecast inventory')
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'short', 'reduced', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    report = run(args.folder, args.short, args.reduced)
    payload = json.dumps(report, allow_nan=False, separators=(',', ':')).encode()
    with args.output.open('xb') as stream:
        stream.write(gzip.compress(payload, mtime=0))
