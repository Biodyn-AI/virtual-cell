"""One bounded tqdm-only IPC observation; never import LM, h5py or a model.

Ordinary outputs stay in a fresh private prefix. The genuine multiprocessing
RLock may create/unlink its own POSIX semaphore in /dev/shm, as authorized.
"""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile

TQDM_ROOT = Path('/run/user/1000/vhcell-lm-payloads-32884fxb/wheels/wheel_tqdm')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    os.umask(0o077)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536,) * 2)
    signal.alarm(8)
    private = Path(tempfile.mkdtemp(prefix='vhcell-tqdm-maps-', dir='/run/user/1000'))
    print(json.dumps({'private_prefix': str(private)}), flush=True)
    for name in ['tmp', 'cache', 'config']:
        (private / name).mkdir(mode=0o700)
    for name, folder in [('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', 'cache'), ('XDG_CONFIG_HOME', 'config')]:
        os.environ[name] = str(private / folder)
    os.chdir(private)
    forbidden = ['lm', '_pythonlm', 'pyLM', 'h5py', 'numpy']
    if any(name in sys.modules for name in forbidden):
        raise RuntimeError('Diagnostic starts without native/model/array packages')
    before_import = Path('/proc/self/maps').read_text()
    import tqdm
    if not Path(tqdm.__file__).resolve().is_relative_to(TQDM_ROOT) or tqdm.__version__ != '4.67.1':
        raise RuntimeError('Exact staged tqdm required')
    before_lock = Path('/proc/self/maps').read_text()
    lock = tqdm.tqdm.get_lock()
    sem = lock.mp_lock._semlock
    import _multiprocessing
    import multiprocessing.synchronize
    if type(sem) is not _multiprocessing.SemLock:
        raise RuntimeError('Genuine native stdlib SemLock required')
    lock.acquire()
    lock.release()
    after_lock = Path('/proc/self/maps').read_text()
    matching = []
    for line in after_lock.splitlines():
        fields = line.split(None, 5)
        start, end = [int(part, 16) for part in fields[0].split('-')]
        if start <= sem.handle < end:
            matching.append({'raw': line, 'start': start, 'end': end,
                             'permissions': fields[1], 'offset': int(fields[2], 16),
                             'device': fields[3], 'inode': int(fields[4]),
                             'path': fields[5] if len(fields) == 6 else None})
    prohibited = [name for name in sys.modules if name in forbidden or name.startswith('pyLM.')]
    if prohibited or len(matching) != 1:
        raise RuntimeError('Unexpected imported package or ambiguous semaphore mapping')
    files = [tqdm.__file__, TQDM_ROOT / 'tqdm/std.py',
             multiprocessing.synchronize.__file__, Path(sys.executable).resolve()]
    # uv's pinned interpreter embeds _multiprocessing, rather than loading a .so.
    # Preserve its real module origin and bind built-in code to interpreter bytes.
    module_origin = _multiprocessing.__spec__.origin
    if module_origin == 'built-in':
        if '_multiprocessing' not in sys.builtin_module_names:
            raise RuntimeError('Inconsistent built-in module identity')
    elif _multiprocessing.__file__:
        files.append(_multiprocessing.__file__)
    else:
        raise RuntimeError('Unverifiable multiprocessing module origin')
    report = {'schema': 'vhcell.tqdm_deleted_mapping_diagnostic.v1',
              'no_LM_h5py_numpy_model_or_SSA_import': not prohibited,
              'private_prefix': str(private), 'PID': os.getpid(),
              'one_cpu_affinity': sorted(os.sched_getaffinity(0)),
              'semaphore': {'class': type(sem).__module__ + '.' + type(sem).__name__,
                            'handle': sem.handle, 'name': sem.name,
                            'kind': sem.kind, 'maxvalue': sem.maxvalue},
              'handle_mapping': matching[0],
              'dev_shm_device': [os.major(Path('/dev/shm').stat().st_dev),
                                 os.minor(Path('/dev/shm').stat().st_dev)],
              'page_size': os.sysconf('SC_PAGE_SIZE'),
              'multiprocessing_module_origin': module_origin,
              'maps_before_import': before_import, 'maps_before_lock': before_lock,
              'maps_after_lock': after_lock,
              'source_files': {str(p): {'bytes': Path(p).stat().st_size, 'SHA256': sha(p)} for p in files},
              'script_SHA256': sha(__file__),
              'scope': 'Software IPC diagnostic only. Does not reconstruct the earlier exited process mapping or certify any deleted ELF.'}
    body = (json.dumps(report, indent=2) + '\n').encode()
    if len(body) > 65536:
        raise RuntimeError('Diagnostic output cap')
    with (private / 'diagnostic.json').open('xb') as handle:
        handle.write(body)
    print(json.dumps({'private_prefix': str(private), 'bytes': len(body),
                      'SHA256': sha(private / 'diagnostic.json'), 'mapping': matching[0]}))


if __name__ == '__main__':
    main()
