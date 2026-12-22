import numpy as np
import pytest
import torch

from scripts import repeat_mentor_learning as mentor
from scripts.repeat_surface_network import grid_cdf


def test_teacher_only_block_is_not_in_student_inputs():
    class Teacher:
        def __call__(self, ref, query):
            assert not torch.is_grad_enabled()
            assert ref.shape == (2, 128, 13) and query.shape == (2, 128, 7)
            return grid_cdf(ref[:, :, 7:])

    cells = torch.zeros(2, 256, 13)
    ref, query, labels = mentor.lesson(cells, Teacher())
    cells[:, 16:128] = 100
    smaller, visible, new = mentor.lesson(cells, Teacher())
    assert smaller.shape == (2, 16, 13) and visible.shape == (2, 128, 7)
    assert torch.equal(smaller, ref) and torch.equal(visible, query)
    assert torch.equal(labels['hard'], new['hard'])
    assert not torch.equal(labels['soft'], new['soft'])
    cells[:, 128:, 7:] = 99
    same, unlabelled, changed = mentor.lesson(cells, Teacher())
    assert torch.equal(same, ref) and torch.equal(unlabelled, query)
    assert torch.equal(changed['hard'], grid_cdf(cells[:, 128:, 7:]))
    assert torch.equal(changed['soft'], .75 * grid_cdf(cells[:, :128, 7:]) + .25 * changed['hard'])
    with pytest.raises(ValueError):
        mentor.lesson(cells[:, :-1], Teacher())


def test_students_reload_and_need_only_sixteen_rows(tmp_path):
    torch.manual_seed(464)
    teacher = mentor.channel.network()
    student = mentor.capture.network()
    panels = {'sample': torch.randint(0, 20, (300, 13)).numpy()}
    states = mentor.train(panels, [1.], teacher, student, 'stable', steps=1, batch=2)
    assert all(p.grad is None for p in teacher.parameters())
    assert any(not torch.equal(p, states['hard'][k]) for k, p in states['soft'].items())
    for name in mentor.MODES:
        path = tmp_path / (name + '_mentor.pt')
        torch.save(states, path)
        path.with_suffix('.sha256').write_text(mentor.digest(path) + '  ' + path.name)
    models, hashes = mentor.load(tmp_path)
    assert len(hashes) == 2 and set(models) == set(mentor.NETS)
    sample = dict(x=np.ones((16, 7), int), y=np.zeros((16, 6), int), query=np.ones((768, 7), int))
    field = mentor.predict(models, sample)
    assert list(field) == mentor.INDIVIDUALS
    for p in field.values():
        assert p.shape == (768, 6, 64) and p.dtype == np.float32
        assert np.isfinite(p).all() and np.diff(p).min() >= -1e-5
    with pytest.raises(ValueError):
        mentor.predict(models, dict(**sample, hidden=np.ones((768, 6))))
    with pytest.raises(ValueError):
        mentor.predict(models, {**sample, 'x': np.ones((128, 7), int)})
    path.write_bytes(b'wrong')
    with pytest.raises(ValueError):
        mentor.load(tmp_path)
