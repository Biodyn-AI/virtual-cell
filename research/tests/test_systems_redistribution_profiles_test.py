"""Study 794. Brute-force synthetic comparisons before historical packet access."""
import numpy as np
import pytest

from scripts import systems_redistribution_profiles_test as score


def test_field_and_interleaved_historical_map():
    names, spec, groups = score.roster()
    assert (len(names), len(groups['field']), len(groups['unrestricted'])) == (51245, 50692, 51244)
    assert (len(groups['singles']), len(groups['own_pairs']), len(groups['controls'])) == (184, 552, 12)
    assert set(groups['field']).isdisjoint(groups['own_pairs'])
    assert sorted([*groups['field'], *groups['own_pairs']]) == groups['unrestricted'].tolist()
    old_names, _ = score.build_field(score.METHODS[:173])
    assert [names[i] for i in groups['historical']] == old_names
    assert [names[i] for i in groups['study772']] == ['50%:regional_core+regional_mixed']
    for i in groups['controls']:
        a, b, _ = spec[i]
        assert {score.METHODS[a], score.METHODS[b]} <= {'profile_flat', 'profile_boost', 'profile_ridge'}


def toy():
    labels = [score.NOMINEE, score.NET, '688.zero', 'third']
    names, spec = score.build_field(labels)
    chromosome = np.array(['Y', 'X', 'Y', 'Z', 'Z', 'Z'])
    truth = np.array([[2., 3., 1., 1., 4., 1.], [1., 9., 7., 8., 2., 7.]]).T
    pred = np.stack([truth+.5, truth+np.where(chromosome=='Z', 0., 2.)[:, None],
                     np.zeros_like(truth), truth-np.where(chromosome=='Z', 2., 0.)[:, None]])
    panel = score.losses(pred, truth, truth-1, chromosome, spec)
    groups = {'field': np.array([1, 2, 3]), 'unrestricted': np.arange(1, len(spec))}
    return labels, names, spec, groups, chromosome, truth, pred, panel


def test_mixing_before_absolute_error_and_weighting_rotations():
    _, _, spec, _, chrom, y, p, panel = toy()
    fixed = np.stack([np.abs(w*p[i]+(1-w)*p[j]-y) for i, j, w in spec])
    np.testing.assert_allclose(panel['split_points'], fixed.mean(1).T)
    np.testing.assert_allclose(panel['points'], fixed.mean((1, 2)))
    for i, c in enumerate(np.unique(chrom)):
        np.testing.assert_allclose(panel['omissions'][i], fixed[:, chrom != c].mean((1, 2)))
        assert panel['reference'][i] == (chrom == c).sum()


def test_exhaustive_selection_against_gene_resampling():
    labels, names, spec, groups, chrom, y, p, panel = toy()
    draws = 113
    rows = score.intervals(panel, labels, names, groups, draws)
    costs = np.stack([np.abs(w*p[i]+(1-w)*p[j]-y).mean(1) for i, j, w in spec])
    chromosomes = sorted(set(chrom))
    rng = np.random.default_rng(689)
    errors = []
    for sample in rng.integers(3, size=(draws, 3)):
        indices = np.concatenate([np.flatnonzero(chrom == chromosomes[j]) for j in sample])
        errors.append(costs[:, indices].mean(1))
    errors = np.array(errors)
    for group, ids in groups.items():
        row = rows[score.NOMINEE][group]
        gains = errors[:, ids].min(1) - errors[:, 0]
        np.testing.assert_allclose([row['lower_97_5'], row['upper_97_5']], np.quantile(gains, [.0125, .9875]))
        for i, c in enumerate(chromosomes):
            losses = costs[:, chrom != c].mean(1)
            assert row['omissions'][i] == pytest.approx(losses[ids].min()-losses[0])
    assert len(set(rows[score.NOMINEE]['field']['omit_winner'])) > 1
    assert rows[score.NOMINEE]['reference']['gain'] == pytest.approx(.5)
    assert rows['reference']['688.zero']['gain'] == pytest.approx(y.mean()-1.)
    assert rows[score.NET][score.NOMINEE]['gain'] == pytest.approx(-.5)


def test_one_missing_historical_estimate_cannot_pass():
    _, _, spec, groups, _, _, _, panel = toy()
    ids = groups['unrestricted']
    old = {k: panel[k][..., ids].copy() for k in ('sums', 'omissions', 'points', 'split_points')}
    old.update(chromosomes=panel['chromosomes'], counts=panel['counts'])
    score.check_history(panel, old, ids)
    old['sums'][0, -1] += .003
    with pytest.raises(AssertionError):
        score.check_history(panel, old, ids)


def test_missing_or_changed_axis_and_null_control():
    labels, _, spec, _, chrom, y, p, _ = toy()
    original = dict(common=np.array(list('abcdef')), chromosome=chrom,
                    groups=np.arange(len(y)) % 4, labels=labels[:3], predictions=p[:3])
    extra = dict(original, labels=labels, predictions=p)
    score.align(original, extra, labels, 3)
    with pytest.raises(AssertionError):
        score.align(original, dict(extra, common=extra['common'][::-1]), labels, 3)
    with pytest.raises(AssertionError):
        score.align(original, dict(extra, predictions=p+.0001), labels, 3)
    with pytest.raises(ValueError):
        score.align(original, dict(extra, predictions=p[:, :-1]), labels, 3)
    with pytest.raises(ValueError):
        score.losses(p, y, y*np.nan, chrom, spec)


def test_required_repeat_omission_and_two_level_limits():
    def run(x):
        return {score.NOMINEE: {k: dict(gain=x, lower_97_5=x, lower_98_75=-x, omissions=[x, x])
                                for k in ('field', 'unrestricted')}}
    panel = dict(chromosomes=['X', 'Y'], runs={'16384': run(1.)})
    with pytest.raises(ValueError):
        score.passes([panel, panel], 'field', '97_5')
    panel['runs']['65536'] = run(.3)
    assert score.passes([panel, panel], 'field', '97_5')
    assert not score.passes([panel]*4, 'field', '98_75')
    panel['runs']['65536'][score.NOMINEE]['field']['omissions'][0] = 0.
    assert not score.passes([panel, panel], 'field', '97_5')


def test_authenticated_receipt_requires_complete_design(tmp_path):
    signature = dict(study=793, nominee=score.NOMINEE)
    files = {f'{tag}/{panel}/{key}': '0'*64 for tag in score.PANELS for panel in score.PANELS[tag]
             for key in ('forecasts.npz', 'issued.json')}
    path = tmp_path/'release.json'
    pin = score.write(path, dict(signature, files=files))
    assert score.release_files(path, pin, signature) == files
    with pytest.raises(ValueError):
        score.release_files(path, 'f'*64, signature)
    with pytest.raises(ValueError):
        score.release_files(path, pin, dict(signature, nominee=score.NET))
    del files['serum/Trento_primary/forecasts.npz']
    path = tmp_path/'missing.json'
    pin = score.write(path, dict(signature, files=files))
    with pytest.raises(ValueError):
        score.release_files(path, pin, signature)


def test_wrong_profile_average():
    p = np.zeros((len(score.METHODS), 3, 2))
    p[score.METHODS.index(score.NET)] = 2.
    p[score.METHODS.index('regional_core')] = 4.
    p[score.METHODS.index('profile_average')] = 2.
    score.check_average(p)
    p[-1, 0, 0] += .2
    with pytest.raises(AssertionError):
        score.check_average(p)


def test_full_panel_preserves_all_reference_and_rotation_contrasts():
    labels, names, _, groups, _, _, _, panel = toy()
    packet = score.report(panel, labels, names, groups, 1.)
    assert packet['genes'] == 6 and packet['q'] == 1.
    assert list(packet['runs']) == ['16384', '65536']
    assert packet['runs']['16384'][score.NOMINEE]['field']['gain'] > 0
    assert packet['runs']['16384'][score.NOMINEE]['unrestricted']['gain'] < 0
    assert packet['rotations']['reference'] == [1., 1.]
    for label in labels:
        np.testing.assert_array_equal(packet['rotations'][label], panel['split_points'][:, labels.index(label)])


def test_synthetic_packet_reconstruction_and_full_loss_alignment(tmp_path, monkeypatch):
    """Rehearse the full roster without reading any study forecasts or outcomes."""
    rng = np.random.default_rng(42)
    site, tag, panel = 'Barcelona', 'oxygen', 'Barcelona_primary'
    home = tmp_path/'old'
    private = tmp_path/'acquisition'
    issued = tmp_path/'new'
    previous, current = home/'predictions'/panel, issued/tag/panel
    for folder in (previous, current, private):
        folder.mkdir(parents=True)
    monkeypatch.setitem(score.HOMES, tag, home)
    monkeypatch.setattr(score, 'SOURCE', issued)
    monkeypatch.setattr(score.assay, 'PRIVATE', private)
    axis = np.arange(8)
    raw = rng.exponential(size=(8, 2, 2, 2))
    np.savez(private/(site+'.npz'), common=axis, raw=raw)
    acquisition = score.write(private/'issued.json', dict(lock='lock', synthetic=False,
                              files=score.serum.inventory(private)))
    chrom = np.repeat(['A', 'B', 'C', 'D'], 2)
    groups = score.serum.split.split_axis(chrom)
    p = rng.normal(size=(185, 8, 2))
    p[score.METHODS.index('688.zero')] = 0.
    p[-1] = sum(w*p[score.METHODS.index(k)] for w, k in
                [(.5, score.NET), (.25, 'regional_core'), (.25, 'regional_mixed')])
    for n, folder in [(173, previous), (185, current)]:
        np.savez(folder/'forecasts.npz', common=axis, chromosome=chrom, groups=groups,
                 labels=score.METHODS[:n], predictions=p[:n])
    metadata = dict(lock='lock', synthetic=False, acquisition=acquisition)
    note = score.write(previous/'issued.json', dict(**metadata, setting=panel,
                       methods=score.METHODS[:173], files=score.serum.inventory(previous)))
    bank = score.write(previous.parent/'frozen.json', dict(**metadata, panels={panel: note}))
    monkeypatch.setitem(score.PRIOR, tag, bank)
    names, spec, rivals = score.roster()
    actual = score.reconstruct(tag, panel, spec)
    y, ref = score.serum.answers(raw, groups, .1)
    old_names, old_spec = score.build_field(score.METHODS[:173])
    old = score.losses(p[:173], y, ref, chrom, old_spec)
    scores = home/'assessment'/panel
    scores.mkdir(parents=True)
    np.savez(scores/'losses.npz', **old)
    score.write(scores/'field.json', dict(labels=score.METHODS[:173], names=old_names, spec=old_spec))
    report = score.write(scores/'summary.json', dict(files=score.serum.inventory(scores)))
    digest = score.write(scores.parent/'decisions.json', dict(study=770, frozen=bank, synthetic=False,
                         panels={panel: report}))
    monkeypatch.setitem(score.SCORES, tag, digest)
    score.check_prior(tag, panel, actual, names, spec, rivals['historical'])
    summaries = score.intervals(actual, score.METHODS, names, rivals, 16)
    primary = summaries[score.NOMINEE]
    assert set(rivals).issubset(primary) and score.PAIR in primary
    assert len(set(score.METHODS) & set(summaries[score.NET])) == 184
    assert primary['unrestricted']['gain'] <= primary['field']['gain']
