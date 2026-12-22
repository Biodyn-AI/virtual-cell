"""Authenticate file-backed mappings, with one live-handle-proven IPC exception.

This does not weaken the frozen direct-import observer. A deleted mapping is
accepted only as a transient, unhashed semaphore page belonging to tqdm's real
standard-library RLock. It is never represented as an authenticated ELF file.
No lock, import-order change or native model is created by observation.
"""
import hashlib
import os
from pathlib import Path
import re
import sys


def existing_tqdm_semaphore(tqdm_class):
    """Inspect an existing lock only; calling get_lock would change the process."""
    lock = vars(tqdm_class).get('_lock')
    if lock is None:
        return None
    standard = sys.modules.get('tqdm.std')
    synchronize = sys.modules.get('multiprocessing.synchronize')
    native = sys.modules.get('_multiprocessing')
    if (standard is None or synchronize is None or native is None
            or type(lock) is not standard.TqdmDefaultWriteLock
            or type(lock.mp_lock) is not synchronize.RLock
            or type(lock.mp_lock._semlock) is not native.SemLock
            or lock.mp_lock not in lock.locks):
        raise ValueError('Existing tqdm lock is not the verified stdlib RLock')
    sem = lock.mp_lock._semlock
    return {'class': '_multiprocessing.SemLock', 'handle': sem.handle,
            'kind': sem.kind, 'maxvalue': sem.maxvalue, 'name': sem.name}


def classify_maps(text, semaphore, shm_device, page_size):
    """Pure classification; semaphore evidence must come from the live helper."""
    records = []
    for line in text.splitlines():
        fields = line.split(None, 5)
        if len(fields) < 6 or not fields[5].startswith('/'):
            continue
        start, end = [int(value, 16) for value in fields[0].split('-')]
        device = [int(value, 16) for value in fields[3].split(':')]
        if (end <= start or len(device) != 2 or int(fields[4]) <= 0
                or re.fullmatch(r'[r-][w-][x-][ps]', fields[1]) is None):
            raise ValueError('Invalid mapped-file identity')
        records.append({'path': fields[5], 'start': start, 'end': end,
                        'permissions': fields[1], 'offset': int(fields[2], 16),
                        'device_major': device[0], 'device_minor': device[1],
                        'inode': int(fields[4]), 'raw': line})
        if len(records) > 1024:
            raise ValueError('Mapped-segment cap')
    if semaphore is not None and (
            semaphore.get('class') != '_multiprocessing.SemLock'
            or type(semaphore.get('handle')) is not int or semaphore['handle'] <= 0
            or semaphore['handle'] % page_size or semaphore.get('kind') != 0
            or semaphore.get('maxvalue') != 1 or semaphore.get('name') is not None):
        raise ValueError('Unverified live semaphore evidence')
    files, ipc = {}, []
    for row in records:
        if row['path'].endswith(' (deleted)'):
            aliases = [other for other in records if (other['device_major'], other['device_minor'], other['inode'])
                       == (row['device_major'], row['device_minor'], row['inode'])]
            if (semaphore is None or re.fullmatch(r'/dev/shm/sem\.[A-Za-z0-9]{6} \(deleted\)', row['path']) is None
                    or row['permissions'] != 'rw-s' or row['offset'] != 0
                    or (row['device_major'], row['device_minor']) != tuple(shm_device)
                    or row['start'] != semaphore['handle'] or row['end'] - row['start'] != page_size
                    or len(aliases) != 1 or ipc):
                raise ValueError('Cannot authenticate unknown/deleted mapped file')
            ipc.append(dict(row, semaphore=dict(semaphore), content_hashed=False,
                            classification='live_stdlib_tqdm_RLock_transient_POSIX_semaphore'))
            continue
        identity = {name: row[name] for name in ['path', 'device_major', 'device_minor', 'inode']}
        if row['path'] in files and files[row['path']] != identity:
            raise ValueError('Conflicting mapped identities for one path')
        files[row['path']] = identity
        if len(files) > 512:
            raise ValueError('Mapped-file count cap')
    if semaphore is not None and len(ipc) != 1:
        raise ValueError('Live semaphore has no uniquely proven mapping')
    return [files[key] for key in sorted(files)], ipc


def observe(tqdm_class):
    # Keep strong references to the class-owned lock throughout the snapshot.
    semaphore = existing_tqdm_semaphore(tqdm_class)
    maps = Path('/proc/self/maps').read_text()
    shm = Path('/dev/shm').stat()
    rows, ipc = classify_maps(maps, semaphore,
                             (os.major(shm.st_dev), os.minor(shm.st_dev)),
                             os.sysconf('SC_PAGE_SIZE'))
    elfs = {}
    for row in rows:
        path = Path(row['path'])
        before = path.stat()
        if (before.st_ino != row['inode'] or os.major(before.st_dev) != row['device_major']
                or os.minor(before.st_dev) != row['device_minor'] or not path.is_file()):
            raise ValueError('Mapped path does not identify observed inode')
        checksum = hashlib.sha256()
        with path.open('rb') as handle:
            magic = handle.read(4)
            checksum.update(magic)
            for body in iter(lambda: handle.read(1024**2), b''):
                checksum.update(body)
        after = path.stat()
        if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
            raise ValueError('Mapped file changed during inspection')
        row.update(bytes=after.st_size, SHA256=checksum.hexdigest())
        if magic == b'\x7fELF':
            identity = {key: row[key] for key in ['bytes', 'inode', 'device_major', 'device_minor']}
            identity['sha256'] = row['SHA256']
            canonical = str(path.resolve())
            if canonical in elfs and elfs[canonical] != identity:
                raise ValueError('Conflicting canonical ELF identity')
            elfs[canonical] = identity
    return {'ELF_files': elfs, 'transient_IPC': ipc,
            'authenticated_regular_files': rows,
            'maps_SHA256': hashlib.sha256(maps.encode()).hexdigest(),
            'scope': 'Regular mapped files authenticated by inode/device/bytes; live semaphore IPC recorded separately without content authentication.'}
