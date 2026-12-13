import itertools

import numpy as np
import pytest
from scipy import sparse

from wfc import build_compatibility, CompatibilityTable, ContradictionError, PatternLibrary, WFCSolver, WFCSolverEnhanced, WFCSolverEnhanced2, MRFSolver

SOLVERS = [WFCSolver, WFCSolverEnhanced, WFCSolverEnhanced2, MRFSolver]


@pytest.mark.parametrize("cls", SOLVERS)
def test_seed_start_token_and_repeated_calls(cls, independent_library):
    lib = independent_library
    table = build_compatibility(lib)
    solver = cls(table, lib.frequencies)
    a = solver.solve(3, 4, seed=4, start_token=2)
    b = solver.solve(3, 4, seed=4, start_token=2)
    np.testing.assert_array_equal(a, b)
    assert a[0, 0] == 2
    table.validate_grid(a)
    assert solver.solve(1, 1, seed=0, start_token=1).item() == 1


@pytest.mark.parametrize("cls", SOLVERS)
def test_incompatible_singleton_is_not_success(cls, incompatible_library):
    lib = incompatible_library
    solver = cls(build_compatibility(lib), lib.frequencies)
    assert solver.solve(1, 1).item() == 0  # open boundaries impose no neighbors
    for shape in [(1, 2), (2, 1), (2, 2)]:
        with pytest.raises(ContradictionError):
            solver.solve(*shape, seed=0)


@pytest.mark.parametrize("cls", SOLVERS)
@pytest.mark.parametrize("kwargs", [{"H": 0}, {"W": -1}, {"H": 1.5}, {"seed": -1}, {"start_token": -1}, {"start_token": 3}])
def test_request_validation(cls, kwargs, independent_library):
    lib = independent_library
    args = {"H": 2, "W": 2, **kwargs}
    with pytest.raises(ValueError):
        cls(build_compatibility(lib), lib.frequencies).solve(**args)


def test_ac4_counts_do_not_overflow():
    k = 32769
    lib = PatternLibrary(np.zeros((k, 1, 1, 1), dtype=np.uint8))
    # Reciprocal star graph has K supports for token zero and O(K) edges.
    rows = np.r_[np.zeros(k, dtype=int), np.arange(1, k)]
    cols = np.r_[np.arange(k), np.zeros(k - 1, dtype=int)]
    matrix = sparse.csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(k, k))
    table = CompatibilityTable((matrix,) * 4, lib.fingerprint)
    solver = WFCSolverEnhanced2(table, lib.frequencies)
    wave = np.ones((1, 2, k), dtype=bool)
    support = solver._initialize(wave)
    assert support.dtype == np.int32
    assert support[0, 0, 1, 0] == k
    assert (support >= 0).all()
    table.validate_grid(solver.solve(1, 2, seed=0, start_token=k - 1))


@pytest.mark.parametrize("cls", SOLVERS)
def test_unsupported_start_token_raises(cls):
    lib = PatternLibrary(np.arange(2, dtype=np.uint8).reshape(2, 1, 1, 1))
    matrix = sparse.csr_matrix([[True, False], [False, False]])
    table = CompatibilityTable((matrix,) * 4, lib.fingerprint)
    with pytest.raises(ContradictionError):
        cls(table, lib.frequencies).solve(1, 2, start_token=1)


def test_sparse_propagators_against_exhaustive_small_graphs():
    rng = np.random.default_rng(10)
    lib = PatternLibrary(np.arange(3, dtype=np.uint8).reshape(3, 1, 1, 1))
    for _ in range(20):
        up = rng.random((3, 3)) < 0.5
        right = rng.random((3, 3)) < 0.5
        table = CompatibilityTable(tuple(sparse.csr_matrix(m) for m in (up, right, up.T, right.T)), lib.fingerprint)
        valid = set()
        for cells in itertools.product(range(3), repeat=4):
            a, b, c, d = cells
            if right[a, b] and right[c, d] and up[c, a] and up[d, b]:
                valid.add(cells)
        for seed in range(3):
            outcomes = []
            for cls in SOLVERS:
                try:
                    grid = cls(table, lib.frequencies).solve(2, 2, seed=seed)
                except ContradictionError:
                    outcomes.append(None)
                else:
                    cells = tuple(grid.flat)
                    assert cells in valid
                    outcomes.append(cells)
            # Both propagation implementations reach the same fixed point and
            # weighted observations; MRF intentionally has a different strategy.
            assert outcomes[0] == outcomes[1] == outcomes[2]


@pytest.mark.parametrize("cls", SOLVERS)
def test_solver_works_with_bare_custom_table_and_uniform_weights(cls, tmp_path):
    from wfc import CompatibilityTable
    from scipy import sparse

    # A custom alternating-token constraint has no source, patches, or decoder.
    adjacency = sparse.csr_matrix([[False, True], [True, False]])
    table = CompatibilityTable((adjacency,) * 4, rule_name="alternating")
    path = tmp_path / "bare-table.npz"
    table.save(path)
    solver = cls(CompatibilityTable.load(path))
    assert solver.frequencies.tolist() == [1, 1]
    grid = solver.solve(4, 5, seed=2, start_token=0)
    np.testing.assert_array_equal(grid, np.indices((4, 5)).sum(axis=0) % 2)


@pytest.mark.parametrize("frequencies", [[1], [0, 1, 2], [np.nan, 1, 2]])
def test_solver_validates_weights_without_a_library(frequencies, independent_library):
    table = build_compatibility(independent_library)
    with pytest.raises(ValueError, match="frequencies"):
        WFCSolverEnhanced(table, frequencies)
