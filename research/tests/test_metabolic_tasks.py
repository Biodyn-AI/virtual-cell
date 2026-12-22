"""Task regression must not count solver failure as expected biological failure."""

import pytest

from vhcell.metabolism import classify_task_status


@pytest.mark.parametrize(
    ("should_fail", "status", "expected"),
    [
        (False, "optimal", "passed"),
        (True, "infeasible", "passed"),
        (False, "infeasible", "failed"),
        (True, "optimal", "failed"),
        (True, "time_limit", "indeterminate"),
        (False, "undefined", "indeterminate"),
    ],
)
def test_task_verdict_requires_a_decisive_solver_status(should_fail, status, expected):
    assert classify_task_status(should_fail, status) == expected
