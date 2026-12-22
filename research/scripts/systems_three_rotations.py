"""Study 792. Isolate the historical 173 predictors and add three-rotation support."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
SCRIPT = 'scripts/systems_three_rotations.py'
TEST = 'tests/test_systems_three_rotations.py'
ORIGIN = 'results/systems_oxygen_test_lock.json'
PIN = '1c68d40bbe9ad4a5d7dc20e6f5e4b584983d2e607b46d2ee9f8a1f060f32eef3'
# Each source digest must also agree with the signed 770 inventory. Only these
# expressions may change. In particular 4 folds and 4 nuisance targets stay fixed.
EDITS = {
    'scripts/systems_serum_split.py': (
        '977356cc2ebf3bbdfcf2f6466a9026a1687860f0ed237e7e6ea629bed641e56e',
        ('raw.shape[3] not in (2, 4)', 'raw.shape[3] not in (2, 3, 4)')),
    'scripts/systems_serum_baselines.py': (
        '5c384555da860938a695144f6ef5db76676eded767926e3361bc3917daeb8d64',
        ('raw.shape[1:] not in ((2,2,2), (2,2,4))',
         'raw.shape[1:] not in ((2,2,2), (2,2,3), (2,2,4))')),
    'src/vhcell/systems_serum_posterior.py': (
        '1f4b7079391da153e99fcc6ea6717321dc4ffb9726a27db8056cddbd293a8778',
        ('r not in (2, 4)', 'r not in (2, 3, 4)')),
    'src/vhcell/systems_regional.py': (
        'c2a0554113a948f700fd5e61181daca00c8a83d4484e8af49ae501202f8ac56c',
        ('r not in (2,4)', 'r not in (2,3,4)')),
    'scripts/systems_regional_score.py': (
        'f06627c7527d7ce609feef38a5c2bf7b7fdc1274beafd8baaad53c0c548fa671',
        ('y.shape[1] not in (2, 4)', 'y.shape[1] not in (2, 3, 4)'),
        ('{first["rotations"], second["rotations"]} != {2, 4}',
         '{first["rotations"], second["rotations"]} not in ({2, 4}, {3})')),
}
THREADS = ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS',
           'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked(path, pin):
    content = path.read_bytes()
    if path.resolve() != path or hashlib.sha256(content).hexdigest() != pin:
        raise ValueError(f'Source drift or symlink: {path}')
    return content


def prepare(root):
    """Build an offline snapshot. Never copy a target assay, forecast or score packet."""
    spec = json.loads(checked(REPO/ORIGIN, PIN))
    serum = 'results/systems_serum_test_lock.json'
    prior = json.loads(checked(REPO/serum, spec['files'][serum]))
    originals = {k:v for k,v in spec['files'].items() if k.startswith(('scripts/', 'src/'))
                 and k.endswith('.py') and 'systems_oxygen_' not in k}
    for key in ('polysomes_context_lock', 'serum_programs', 'serum_posterior_rehearsal'):
        path = 'results/systems_'+key+'.json'
        originals[path] = prior['files'][path]
    if not EDITS.keys() <= originals.keys():
        raise ValueError('Incomplete 770 source inventory')
    dest = root/'snapshot'
    dest.mkdir()
    files = {}
    for key, pin in {**originals, SCRIPT:sha(REPO/SCRIPT), TEST:sha(REPO/TEST)}.items():
        body = checked(REPO/key, pin)
        if key in EDITS:
            expected, *changes = EDITS[key]
            for old, new in changes:
                if pin != expected or body.count(old.encode()) != 1:
                    raise ValueError(f'Unrecognized guard: {key}')
                body = body.replace(old.encode(), new.encode())
        path = dest/key
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(body)
        files[key] = sha(path)
    archives = {k:v for k,v in spec['archives'].items() if 'oxygen-design/' not in k}
    note = dict(study=792, origin=PIN, originals=originals, files=files, archives=archives,
                runtime=spec['runtime'], methods=spec['methods'], families=spec['families'])
    with (root/'lock.json').open('x') as out:
        print(json.dumps(note, indent=2), file=out)
    return sha(root/'lock.json')


def verify(root, pin):
    note = json.loads(checked(root/'lock.json', pin))
    dest = root/'snapshot'
    actual = {str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()}
    if (note['study'] != 792 or note['origin'] != PIN or note['files'] != actual
            or sha(REPO/SCRIPT) != actual[SCRIPT] or any(p.is_symlink() for p in dest.rglob('*'))):
        raise ValueError('Snapshot does not match the pinned package')
    return note


def launch(root, lock_sha, worker, worker_sha, *args):
    """Run an authenticated standalone worker outside the caller's Python import graph."""
    root, worker = Path(root).resolve(), Path(worker).resolve()
    verify(root, lock_sha)
    checked(worker, worker_sha)
    dest = root/'snapshot'
    cmd = [sys.executable, '-I', '-B', dest/SCRIPT, lock_sha, worker, worker_sha, *map(str, args)]
    env = dict(os.environ, **dict.fromkeys(THREADS, '1'))
    subprocess.run(cmd, check=True, cwd=dest, env=env)


def _worker(pin, worker, worker_sha, *args):
    if not sys.flags.isolated or not sys.dont_write_bytecode or any(os.getenv(t) != '1' for t in THREADS):
        raise ValueError('Use launch() to isolate imports and bound thread counts')
    current = os.getpriority(os.PRIO_PROCESS, 0)
    if current < 15:
        os.nice(15-current)
    if sys.platform == 'darwin':
        while subprocess.check_output(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level']).strip() != b'1':
            time.sleep(10)
    note = verify(REPO.parent, pin)
    sys.path[:0] = [str(REPO), str(REPO/'src')]
    from scripts import systems_regional as regional
    from scripts import systems_serum_test as old
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    methods = old.methods()+regional.EXTRA
    if (old.REPO != REPO or len(methods) != 173 or methods != note['methods']
            or regional.families(methods) != note['families']
            or dict(old.runtime(), torch=str(torch.__version__)) != note['runtime']):
        raise ValueError('Historical method, runtime or path drift')
    old.verify(old.BASE, note['archives'])
    checked(Path(worker), worker_sha)
    sys.argv = [worker, *args]
    runpy.run_path(worker, run_name='__main__')


def forecast(dest, axis, raw, q):
    """Write a fresh 770-compatible bank, including all ten caches per fitted mode."""
    import numpy as np
    from scripts import systems_regional as regional
    from scripts import systems_serum_test as old

    if (not sys.flags.isolated or REPO.name != 'snapshot' or old.REPO != REPO):
        raise ValueError('Use the isolated launch() worker')
    axis, raw, dest = np.asarray(axis), np.asarray(raw), Path(dest)
    if (axis.ndim != 1 or axis.dtype.kind not in 'iu' or not len(axis) or axis[0] < 0
            or axis[-1] >= 19301 or np.any(axis[1:] <= axis[:-1]) or q not in (.1, 1.)
            or raw.shape != (len(axis), 2, 2, 3) or raw.dtype.kind not in 'fiu'
            or np.any(raw < 0) or not np.isfinite(raw).all()):
        raise ValueError('Require a sorted coding axis and three complete rotations')
    old.normal_pressure()
    prior, extended, external = old.features(axis)
    ref = old.roster.reference()
    chrom = prior['chromosome']
    np.testing.assert_array_equal(chrom, np.asarray(ref.chromosome)[axis])
    groups = old.split.split_axis(chrom)
    dest.mkdir()
    earlier = dest/'earlier'
    earlier.mkdir()
    shape = (len(axis), 3)
    estimates = {}
    old.append(estimates, {k:np.broadcast_to(v[:, None], shape) for k,v in external.items()}, shape)
    for driver, predictors in ((old.baselines, prior), (old.posterior, extended)):
        for mode in driver.MODES:
            values = driver.run_mode(raw, groups, q, predictors, mode, earlier/mode, old.normal_pressure)
            old.append(estimates, values, shape)
            print(dest.name, mode, len(estimates), flush=True)
    old.families(list(estimates))
    with (earlier/'forecasts.npz').open('xb') as out:
        np.savez_compressed(out, common=axis, chromosome=chrom, groups=groups,
                            labels=list(estimates), predictions=np.stack(list(estimates.values())))
    del estimates
    attrs = regional.attributes(axis, np.asarray(ref.genes))
    regional.predict(raw, axis, chrom, prior['blocks']['source'], attrs, q, earlier, dest)
    labels = old.methods()+regional.EXTRA
    with np.load(dest/'forecasts.npz') as submitted:
        np.testing.assert_array_equal(submitted['labels'], labels)
        np.testing.assert_array_equal(submitted['common'], axis)
        predictions = submitted['predictions']
        if predictions.shape != (173, *shape) or not np.isfinite(predictions).all():
            raise ValueError('Incomplete prediction field')
    return old.write(dest/'issued.json', dict(study=792, lock=sha(REPO.parent/'lock.json'),
                     q=q, methods=labels, files=old.inventory(dest)))


if __name__ == '__main__':
    _worker(*sys.argv[1:])
