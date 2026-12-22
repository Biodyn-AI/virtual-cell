from scripts import systems_pause_serial as runner


def test_serial_runner_rejects_high_pressure_or_low_headroom():
    assert runner.enough(1,63)
    assert runner.enough(2,45)
    assert not runner.enough(4,70)
    assert not runner.enough(2,39)
    assert not runner.enough(0,0)


def test_resume_never_replaces_complete_or_partial_output(tmp_path):
    keys = ['protein_coding','matched_protein_coding','GSE69822_coding']
    for name in keys[1:]:
        (tmp_path/name).mkdir()
        (tmp_path/name/'comparisons.json.gz').touch()
    assert runner.pending(tmp_path,keys)==['protein_coding']
    (tmp_path/keys[0]).mkdir()
    import pytest
    with pytest.raises(ValueError):
        runner.pending(tmp_path,keys)
