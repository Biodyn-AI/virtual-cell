"""Study 792. Exercise only isolated synthetic packets, including split leakage checks."""
import difflib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts import systems_three_rotations as study


def test_snapshot_guards_and_tamper(tmp_path):
    pin = study.prepare(tmp_path)
    note = json.loads((tmp_path/'lock.json').read_text())
    assert pin == study.sha(tmp_path/'lock.json')
    changed = {}
    for key, original in note['originals'].items():
        a, b = study.REPO/key, tmp_path/'snapshot'/key
        assert original == study.sha(a)
        if b.read_bytes() != a.read_bytes():
            delta = difflib.ndiff(a.read_text().splitlines(), b.read_text().splitlines())
            changed[key] = sum(s.startswith('+ ') for s in delta)
    assert changed == {'scripts/systems_serum_split.py': 1,
                       'scripts/systems_serum_baselines.py': 1,
                       'scripts/systems_regional_score.py': 2,
                       'src/vhcell/systems_regional.py': 1,
                       'src/vhcell/systems_serum_posterior.py': 1}
    with pytest.raises(ValueError):
        study.launch(tmp_path, pin, Path(__file__), 'a'*64)
    (tmp_path/'snapshot/scripts/systems_serum_split.py').write_text('pass')
    with pytest.raises(ValueError):
        study.launch(tmp_path, pin, Path(__file__), study.sha(Path(__file__)))
    with pytest.raises(FileExistsError):
        study.prepare(tmp_path)


def test_isolated_split(tmp_path):
    pin = study.prepare(tmp_path)
    worker = Path(__file__).resolve()
    study.launch(tmp_path, pin, worker, study.sha(worker), tmp_path/'snapshot')
    # The caller still imports the unchanged historical module.
    from scripts import systems_serum_split
    with pytest.raises(ValueError):
        systems_serum_split._values(np.ones((8, 2, 2, 3)))


def check_worker(snapshot):
    from scripts import systems_serum_split as split
    from scripts import systems_regional_score as scorer
    assert Path(split.__file__).resolve().is_relative_to(snapshot)
    assert study.REPO == snapshot
    for r in (1, 5):
        with pytest.raises(ValueError):
            split._values(np.ones((8, 2, 2, r)))
    groups = np.repeat(np.arange(4), 6)
    for r in (2, 3, 4):
        raw = np.random.default_rng(r).integers(1, 200, (24, 2, 2, r))
        raw[0] = 0
        for q in (.1, 1.):
            block = split.score(raw, groups, 0, q)
            levels = np.log2(1 + raw[:6]/(q*np.median(raw[6:], axis=0)))
            diff = (levels[:, 1, 1]-levels[:, 0, 1])-(levels[:, 1, 0]-levels[:, 0, 0])
            np.testing.assert_array_equal(block['reference'], diff)
            for k in range(r):
                expected = np.delete(diff, k, axis=1).mean(1)
                np.testing.assert_allclose(block['y'][:, k], expected, atol=1e-14)
                altered = raw.copy()
                altered[:6, :, :, k] += 500
                np.testing.assert_array_equal(split.score(altered, groups, 0, q)['y'][:, k],
                                              block['y'][:, k])
            altered = raw.copy()
            altered[:6] = 99999
            valid = split.validation(raw, groups, 0, 1, q)['y']
            np.testing.assert_array_equal(valid, split.validation(altered, groups, 0, 1, q)['y'])
    row = dict(model='regional', comparison='field', draws=16384,
               gain=-.3, lower_97_5=-.5, omissions=[-.1, -.4])
    report = dict(plan=scorer.PLAN, seed=scorer.base.SEED, schedules=[16384], trigger=[],
                  chromosomes=['1', '2'], files={'field.json': 'same'}, genes=24,
                  comparisons={'field': [row]})
    for a, b in ((2, 4), (4, 2), (3, 3)):
        assert not scorer.passes(dict(report, rotations=a), dict(report, rotations=b))
    for a, b in ((3, 2), (4, 3), (2, 2), (4, 4)):
        with pytest.raises(ValueError):
            scorer.passes(dict(report, rotations=a), dict(report, rotations=b))


if __name__ == '__main__':
    check_worker(Path(sys.argv[1]))
