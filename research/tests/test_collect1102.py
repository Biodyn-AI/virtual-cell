from scripts.collect1102 import selected


def test_new_files_are_disjoint():
    files = list(range(1000))
    assert selected(files)==list(range(12,1000,25))
    assert not set(selected(files)).intersection(files[:1000:25])
