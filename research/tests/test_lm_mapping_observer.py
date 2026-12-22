"""Pure proc-map controls; no native LM, tqdm, h5py or lock construction."""
import importlib.util
from pathlib import Path
import pytest

SPEC = importlib.util.spec_from_file_location('mapping_v2', Path(__file__).parents[1] / 'scripts/observe_lm_mappings_v2.py')


@pytest.fixture
def observer():
    module = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(module)
    return module


def proof():
    return {'class': '_multiprocessing.SemLock', 'handle': 0x70000000,
            'kind': 0, 'maxvalue': 1, 'name': None}


def line(path='/dev/shm/sem.Ab123x (deleted)', permissions='rw-s', offset='00000000',
         device='00:1b', inode='1234', address='70000000-70001000'):
    return f'{address} {permissions} {offset} {device} {inode} {path}'


def test_proven_live_semaphore_is_explicit_unhashed_ipc_not_an_elf(observer):
    files, ipc = observer.classify_maps(line(), proof(), (0, 27), 4096)
    assert files == []
    assert ipc[0]['path'] == '/dev/shm/sem.Ab123x (deleted)'
    assert ipc[0]['inode'] == 1234 and ipc[0]['permissions'] == 'rw-s'
    assert ipc[0]['semaphore'] == proof()
    assert ipc[0]['content_hashed'] is False


@pytest.mark.parametrize('changed', [
    {'path': '/tmp/libexample.so (deleted)'},
    {'path': '/memfd:library (deleted)'},
    {'path': '/dev/shm/sem.Ab123x.evil (deleted)'},
    {'path': '/dev/shm/other (deleted)'},
    {'permissions': 'r-xs'}, {'permissions': 'rw-p'},
    {'offset': '00001000'}, {'device': '00:1c'}, {'inode': '0'},
    {'address': '70000000-70002000'}, {'address': '70001000-70002000'},
])
def test_unknown_or_executable_deleted_maps_still_fail_closed(observer, changed):
    with pytest.raises(ValueError):
        observer.classify_maps(line(**changed), proof(), (0, 27), 4096)


def test_name_and_mapping_alone_cannot_prove_semaphore_ownership(observer):
    with pytest.raises(ValueError):
        observer.classify_maps(line(), None, (0, 27), 4096)
    for field, value in [('handle', 0x70000001), ('kind', 1), ('maxvalue', 2),
                         ('name', '/sem.name'), ('class', 'FakeSemLock')]:
        altered = proof(); altered[field] = value
        with pytest.raises(ValueError):
            observer.classify_maps(line(), altered, (0, 27), 4096)


def test_extra_deleted_or_alias_mapping_cannot_reuse_one_live_handle(observer):
    for extra in [line(address='70001000-70002000', inode='222'),
                  line(path='/tmp/alias', permissions='r-xp', address='70001000-70002000')]:
        with pytest.raises(ValueError):
            observer.classify_maps(line() + '\n' + extra, proof(), (0, 27), 4096)


def test_regular_library_segments_are_merged_only_with_consistent_identity(observer):
    text = line(path='/lib/library.so', permissions='r--p', address='60000000-60001000', device='08:01')
    text += '\n' + line(path='/lib/library.so', permissions='r-xp', address='60001000-60002000', device='08:01', offset='00001000')
    files, ipc = observer.classify_maps(text, None, (0, 27), 4096)
    assert len(files) == 1 and not ipc
    with pytest.raises(ValueError):
        observer.classify_maps(text + '\n' + line(path='/lib/library.so', inode='999'), None, (0, 27), 4096)


def test_missing_handle_mapping_is_not_silently_accepted(observer):
    with pytest.raises(ValueError):
        observer.classify_maps('', proof(), (0, 27), 4096)


def test_no_existing_tqdm_lock_does_not_create_one(observer):
    class UntouchedTqdm:
        @staticmethod
        def get_lock():
            raise AssertionError('Observation must not create a lock')
    assert observer.existing_tqdm_semaphore(UntouchedTqdm) is None
