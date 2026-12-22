import numpy as np
from scripts import systems_division_calibration_solver as s


def test_recover_same_unique_solution():
    matrix=np.diag([64.,10000.,40000.])
    goal=np.array([.5,-.05,1.2])
    def problem(x):
        g=matrix@(x-goal)
        return .5*((x-goal)@g),g
    answer=s.solve(problem,np.zeros(3),method="L-BFGS-B",jac=True,options={"maxiter":1})
    assert answer.success and answer.fallback
    np.testing.assert_allclose(answer.x,goal,atol=1.e-7)
    assert abs(answer.jac).max()<.005
    done=s.solve(problem,goal,method="L-BFGS-B",jac=True)
    assert done.success and not done.fallback
    np.testing.assert_array_equal(done.x,goal)
