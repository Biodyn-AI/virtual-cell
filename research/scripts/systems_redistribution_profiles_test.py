"""Study 794. Matched historical evaluation of profile-based RNA redistribution forecasts."""
import argparse
import gzip
import json

import numpy as np

from scripts import systems_oxygen_test as assay
from scripts import systems_polysomes_context_score as base
from scripts import systems_regional as regional
from scripts import systems_serum_test as serum
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, write
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, draws_for, summary


PLAN = 'docs/repeat_systems_redistribution_profiles_test_plan.md'
PLAN_PIN = 'e902ea484e411b5f53681034db133c6c3e3d9f547d6f6595a3a3e7960d47a989'
ROOT = BASE/'2026-12-18-systems-redistribution-profiles-test'
SOURCE = BASE/'2026-12-18-systems-redistribution-profiles/predictions'
HOMES = {'serum': BASE/'2026-12-18-systems-regional', 'oxygen': assay.ROOT}
PRIOR = {'serum': '7cd2cad02a54e2c48a276011cef9a6ce1f8d8ec40d7d8760b02cc5cc2f2bc429',
         'oxygen': '6a03b5ef5c9c06d2efe96666bb9139ff916e05964020724f5f7af9574e5da752'}
SCORES = {'serum': 'e25bee71dc41d2b137d5092dcb5b692e3d4f477318b3f2f7a3b5f36ff905061b',
          'oxygen': 'a217427979772816c6ab1bc5de7c2c08a016fa9082a6eea4c73c581dcdd9abdb'}
NOMINEE, NET = 'profile_consensus', 'profile_median'
EXTRA = [NOMINEE, NET, 'profile_direct', 'profile_gap', 'profile_no_atlas',
         'profile_scrambled', 'profile_no_starts', 'profile_no_aux',
         'profile_flat', 'profile_boost', 'profile_ridge', 'profile_average']
METHODS = assay.METHODS + EXTRA
PAIR = '50%:regional_core+regional_mixed'
LEAD = ('unrestricted', 'field')
PANELS = {'serum': serum.panels(False), 'oxygen': assay.panels(False)}


def roster():
    names, spec = build_field(METHODS)
    a, b = np.array([s[:2] for s in spec]).T
    own = (a == METHODS.index(NOMINEE)) | (b == METHODS.index(NOMINEE))
    old = (a < 173) & (b < 173)
    masks = dict(field=~own, unrestricted=~own | (a != b), historical=old,
                 singles=~own & (a == b), pairs=~own & (a != b), own_pairs=own & (a != b),
                 new=~own & ~old, study772=np.arange(len(names)) == names.index(PAIR))
    families = {'765.'+k: v for k, v in regional.families(assay.METHODS).items()}
    for key, labels in dict(families, profiles=EXTRA, controls=EXTRA[-4:-1]).items():
        included = np.isin(METHODS, labels)
        masks[key] = ~own & included[a] & included[b]
    groups = {k: np.flatnonzero(mask) for k, mask in masks.items()}
    require(len(names) == 51245 and len(groups['field']) == 50692 and
            len(groups['historical']) == 44807 and len(groups['unrestricted']) == 51244
            and not set(names) & set(groups), 'Competition roster changed')
    return names, spec, groups


def align(original, current, labels, old_size):
    for key in ('common', 'chromosome', 'groups'):
        np.testing.assert_array_equal(original[key], current[key])
    np.testing.assert_array_equal(original['labels'], labels[:old_size])
    np.testing.assert_array_equal(current['labels'], labels)
    p = current['predictions']
    require(p.shape == (len(labels), *original['predictions'].shape[1:]) and
            p.ndim == 3 and p.shape[1] == len(current['common']) and p.shape[2] in (2, 4)
            and np.isfinite(p).all(), 'Missing gene, replicate or prediction')
    np.testing.assert_array_equal(p[:old_size], original['predictions'])
    require(np.all(p[labels.index('688.zero')] == 0.), 'Nonzero zero control')
    return p


def losses(p, y, ref, chrom, spec):
    require(y.ndim == 2 and y.shape == p.shape[1:] == ref.shape and chrom.shape == (len(y),)
            and y.shape[1] in (2, 4) and all(np.isfinite(v).all() for v in (p, y, ref)),
            'Incomplete reference or outcome')
    order = np.unique(chrom).tolist()
    panel = base._panel(p, y, chrom, order, spec)
    reference = np.abs(ref-y)
    panel['reference'] = np.array([reference[chrom == c].mean(1).sum() for c in order])
    panel['reference_rotations'] = reference.mean(0)
    return panel


def check_history(panel, old, ids):
    for key in ('chromosomes', 'counts'):
        np.testing.assert_array_equal(panel[key], old[key])
    # Historical pairs interleave with new pairs rather than forming a prefix.
    for key in ('sums', 'omissions', 'points', 'split_points'):
        np.testing.assert_allclose(panel[key][..., ids], old[key], rtol=2e-13, atol=2e-13)


def intervals(panel, labels, names, groups, draws):
    sums, counts = panel['sums'], panel['counts']
    contests = {NOMINEE: groups, NET: {}}
    raw = compare(sums[None], counts[None], names, len(labels), contests, draws, base.SEED, chunk=32)
    rows = {m: {row['comparison']: row for row in entries} for m, entries in raw.items()}
    for key, ids in groups.items():
        best = ids[panel['omissions'][:, ids].argmin(1)]
        rows[NOMINEE][key]['omit_winner'] = [names[i] for i in best]
    weights = draws_for(len(counts), draws, base.SEED)
    denominator = weights @ counts
    reference = weights @ panel['reference']/denominator
    nominee = weights @ sums[:, labels.index(NOMINEE)]/denominator
    null = weights @ sums[:, labels.index('688.zero')]/denominator
    rows[NOMINEE]['reference'] = summary(NOMINEE, 'reference', 'reference', 1, nominee, reference, draws)
    rows['reference'] = {'688.zero': summary('reference', '688.zero', '688.zero', 1, reference, null, draws)}
    return rows


def schedule(first):
    return ['16384', '65536'] if any(first[NOMINEE][k]['gain'] > 0 for k in LEAD) else ['16384']


def passes(panels, comparison, level):
    require(len(panels) == {'97_5': 2, '98_75': 4}[level], 'Missing study')
    passed = True
    for panel in panels:
        runs = panel['runs']
        require(list(runs) == schedule(runs['16384']), 'Missing or unexpected resampling pass')
        for run in runs.values():
            row = run[NOMINEE][comparison]
            require(len(row['omissions']) == len(panel['chromosomes']), 'Missing omission')
            values = np.array([row['gain'], row['lower_'+level], *row['omissions']], dtype=float)
            passed &= bool(np.isfinite(values).all() and (values > 0).all())
    return passed


def report(panel, labels, names, groups, q):
    sums, counts = panel['sums'], panel['counts']
    runs = {'16384': intervals(panel, labels, names, groups, 16384)}
    if '65536' in schedule(runs['16384']):
        normal_pressure()
        runs['65536'] = intervals(panel, labels, names, groups, 65536)
    serial = {}
    for key in LEAD:
        delta = sums[:, groups[key]] - sums[:, [labels.index(NOMINEE)]]
        serial[key] = assay.sensitivity(delta, counts, .05/(794*795*2))
    rotations = {label: panel['split_points'][:, i].tolist() for i, label in enumerate(labels)}
    rotations['reference'] = panel['reference_rotations'].tolist()
    for key, row in runs['16384'][NOMINEE].items():
        if key in groups:
            rotations[row['winner']] = panel['split_points'][:, names.index(row['winner'])].tolist()
    return dict(genes=int(counts.sum()), q=q, chromosomes=panel['chromosomes'].tolist(),
                rotations=rotations, runs=runs, serial=serial)


def release_files(path, pin, signature):
    note = receipt(path, pin)
    files = note.pop('files')
    paths = {f'{tag}/{panel}/{key}' for tag in PANELS for panel in PANELS[tag]
             for key in ('forecasts.npz', 'issued.json')}
    require(note == signature and set(files) == paths, 'Incomplete or unrecognized release')
    return files


def check_average(p):
    median, core, mixed, average = (p[METHODS.index(m)] for m in
                                    (NET, 'regional_core', 'regional_mixed', 'profile_average'))
    np.testing.assert_allclose(average, (median+(core+mixed)/2)/2, rtol=2e-13, atol=2e-13)


def reconstruct(tag, name, spec):
    source = HOMES[tag]/'predictions'
    bank = receipt(source/'frozen.json', PRIOR[tag])
    note = receipt(source/name/'issued.json', bank['panels'][name])
    require(note['methods'] == assay.METHODS and note['setting'] == name and
            note['synthetic'] is bank['synthetic'] is False and note['lock'] == bank['lock']
            and note['acquisition'] == bank['acquisition'], 'Unmatched historical predictions')
    original = source/name/'forecasts.npz'
    require(sha(original) == note['files']['forecasts.npz'], 'Altered historical packet')
    private = assay.PRIVATE
    if tag == 'serum':
        # The 765 expansion reuses the 760 acquisition and its earlier lock.
        private = serum.PRIVATE
        bank = receipt(serum.ROOT/'predictions/frozen.json', regional.PRIOR)
        require(bank['acquisition'] == note['acquisition'], 'Unmatched serum acquisition')
    site, q = PANELS[tag][name]
    axis, raw = serum.load_site(private, bank['acquisition'], site, bank['lock'], False)
    with np.load(original) as old, np.load(SOURCE/tag/name/'forecasts.npz') as submitted:
        p = align(old, submitted, METHODS, 173)
        check_average(p)
        np.testing.assert_array_equal(axis, submitted['common'])
        chrom = submitted['chromosome']
        groups = submitted['groups']
        np.testing.assert_array_equal(groups, serum.split.split_axis(chrom))
    y, ref = serum.answers(raw, groups, q)
    return losses(p, y, ref, chrom, spec)


def check_prior(tag, name, panel, names, spec, ids):
    source = HOMES[tag]/'assessment'
    note = receipt(source/'decisions.json', SCORES[tag])
    require(note['frozen'] == PRIOR[tag] and note['synthetic'] is False and
            note['study'] == {'serum': 765, 'oxygen': 770}[tag], 'Unmatched prior assessment')
    info = receipt(source/name/'summary.json', note['panels'][name])
    fields = receipt(source/name/'field.json', info['files']['field.json'])
    require(fields['labels'] == assay.METHODS and fields['names'] == [names[i] for i in ids]
            and fields['spec'] == [list(spec[i]) for i in ids], 'Changed historical ordering')
    path = source/name/'losses.npz'
    require(sha(path) == info['files']['losses.npz'], 'Altered historical losses')
    with np.load(path) as old:
        check_history(panel, old, ids)


def inputs():
    files = [PLAN, 'scripts/systems_redistribution_profiles_test.py',
             'tests/test_systems_redistribution_profiles_test.py', 'scripts/systems_oxygen_test.py',
             'scripts/systems_regional.py', 'scripts/systems_polysomes_context_score.py',
             'scripts/systems_serum_reader.py', 'scripts/systems_serum_test.py',
             'scripts/systems_serum_split.py', 'src/vhcell/systems_polysomes_context.py',
             'src/vhcell/systems_source_field.py', 'src/vhcell/systems_comparison.py',
             'src/vhcell/systems_field.py']
    require(sha(REPO/PLAN) == PLAN_PIN and base.SEED == 689, 'Protocol or seed mismatch')
    return dict(study=794, plan=PLAN_PIN, prior=PRIOR, scores=SCORES, seed=base.SEED,
                nominee=NOMINEE, methods=METHODS, code={k: sha(REPO/k) for k in files})


def evaluate(pin, lock):
    from scripts import systems_redistribution_profiles as issue

    entry = inputs()
    require(receipt(ROOT/'lock.json', lock) == entry, 'Scorer changed')
    require(issue.NOMINEE == NOMINEE and issue.METHODS == METHODS and issue.PRIOR == PRIOR
            and issue.PANELS == PANELS, 'Issuer design changed')
    signature = dict(study=793, plan=issue.PLAN, code=issue.stamp(), nominee=NOMINEE,
                     methods=METHODS, prior=PRIOR, sources=json.loads(json.dumps(issue.INPUTS)),
                     runtime=serum.runtime())
    files = release_files(SOURCE/'issued.json', pin, signature)
    serum.verify(SOURCE, files)
    names, spec, groups = roster()
    out = ROOT/'assessment'
    out.mkdir()
    panels = {tag: {} for tag in PANELS}
    decisions = {}
    for q in (.1, 1.):
        for tag, settings in PANELS.items():
            for name, (_, scale) in settings.items():
                if scale != q:
                    continue
                normal_pressure()
                issued = receipt(SOURCE/tag/name/'issued.json', files[f'{tag}/{name}/issued.json'])
                packet = issued.pop('files')['forecasts.npz']
                require(issued == dict(signature, experiment=tag, panel=name)
                        and packet == files[f'{tag}/{name}/forecasts.npz'], 'Crossed panels')
                panel = reconstruct(tag, name, spec)
                check_prior(tag, name, panel, names, spec, groups['historical'])
                path = out/f'{tag}_{name}.npz'
                with path.open('xb') as f:
                    np.savez_compressed(f, **panel)
                row = report(panel, METHODS, names, groups, q)
                row['losses'] = {path.name: sha(path)}
                panels[tag][name] = row
                write(out/f'{tag}_{name}.json', row)
                first = row['runs']['16384'][NOMINEE]
                print(tag, name, {k: (first[k]['winner'], first[k]['gain_pct'], first[k]['lower_97_5'])
                                  for k in (*LEAD, 'singles', 'historical', 'controls', 'study772')}, flush=True)
                del panel
        selected = {t: [v for v in rows.values() if v['q'] == q] for t, rows in panels.items()}
        selected['all'] = [v for rows in selected.values() for v in rows]
        keys = panels['serum']['Trento_primary']['runs']['16384'][NOMINEE]
        tested = [k for k in keys if k in groups or k in METHODS or k in (PAIR, 'reference')]
        decisions[str(q)] = {tag: {k: passes(rows, k, '98_75' if tag == 'all' else '97_5')
                                   for k in tested} for tag, rows in selected.items()}
    require(inputs() == entry and sha(SOURCE/'issued.json') == pin, 'Input changed during scoring')
    document = dict(**entry, lock=lock, issued=pin, names=names, spec=spec,
                    groups={k: ids.tolist() for k, ids in groups.items()}, panels=panels, decisions=decisions)
    path = out/'comparisons.json.gz'
    with path.open('xb') as stream:
        raw = json.dumps(document, allow_nan=False, separators=(',', ':')).encode()
        stream.write(gzip.compress(raw, compresslevel=6, mtime=0))
    return sha(path)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('issued')
    cli.add_argument('lock')
    args = cli.parse_args()
    print(evaluate(args.issued, args.lock))
