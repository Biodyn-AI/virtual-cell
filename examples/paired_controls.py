"""Small counterexample to identifying sample specificity from permutation alone."""

from vhcell.paired import assignment, composition

if __name__ == "__main__":
    print(assignment([[-2, 4], [3, -1]], [[0, 2], [1, 1]]))
    print(composition([[0.8, 0.05, 0.15]], [[0.6, 0.1, 0.3]]))
