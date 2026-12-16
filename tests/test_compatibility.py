import numpy as np
import pytest

from wfc import CompatibilityTable, PatternLibrary, SquishWildcardRule, build_compatibility
from conftest import squish_library


def reference_match(a, b, direction, oy, ox):
    # Pairwise oracle deliberately does not use production edge/signature code.
    if direction == 0: return np.array_equal(a[:oy], b[len(b) - oy:])
    if direction == 2: return np.array_equal(a[len(a) - oy:], b[:oy])
    if direction == 1: return np.array_equal(a[:, a.shape[1] - ox:], b[:, :ox])
    return np.array_equal(a[:, :ox], b[:, b.shape[1] - ox:])


def assert_reference(lib, rule=None):
    table = build_compatibility(lib, rule)
    oy, ox = lib.overlap
    for i, a in enumerate(lib.patterns):
        for j, b in enumerate(lib.patterns):
            for d in range(4):
                if rule is None:
                    expected = reference_match(a, b, d, oy, ox)
                else:
                    # Compare the full overlap using the wildcard definition,
                    # independently of the production rule's edge signatures.
                    left, right = (
                        (a[:-1], b[1:]), (a[:, 1:], b[:, :-1]),
                        (a[1:], b[:-1]), (a[:, :-1], b[:, 1:]),
                    )[d]
                    specified = (left[..., 1:] != 0) & (right[..., 1:] != 0)
                    expected = (
                        np.array_equal(left[..., 0], right[..., 0])
                        and np.array_equal(left[..., 1:][specified], right[..., 1:][specified])
                    )
                assert bool(table.matrices[d][i, j]) == expected
    return table


@pytest.mark.parametrize("shape, overlap", [((3, 3), (2, 2)), ((2, 3), (1, 2)), ((2, 3), (0, 0)), ((3, 2), (0, 1)), ((3, 4), (1, 2)), ((1, 1), (0, 0))])
def test_png_compatibility_reference(shape, overlap):
    rng = np.random.default_rng(0)
    sample = rng.integers(0, 2, (shape[0] + 2, shape[1] + 2, 1), dtype=np.uint8)
    patches = [sample[y:y + shape[0], x:x + shape[1]] for y in range(3) for x in range(3)]
    assert_reference(PatternLibrary(np.stack(patches), overlap=overlap))


@pytest.mark.parametrize("shape", [(3, 3), (3, 4), (4, 3), (4, 4), (5, 5)])
def test_squish_compatibility_matches_wildcard_overlap(shape):
    table = assert_reference(squish_library(*shape), SquishWildcardRule())
    assert all(t.nnz > 0 for t in table.matrices)


def test_same_patches_support_independent_rules_and_metadata():
    from dataclasses import replace

    library = squish_library()
    standard = build_compatibility(library)
    special = build_compatibility(library, SquishWildcardRule())
    assert standard.rule_name == "overlap"
    assert special.rule_name == "squish-wildcard"
    assert any((a != b).nnz for a, b in zip(standard.matrices, special.matrices))
    without_metadata = replace(library, metadata={})
    repeated = build_compatibility(without_metadata, SquishWildcardRule())
    special.validate_library(without_metadata)
    assert all((a != b).nnz == 0 for a, b in zip(special.matrices, repeated.matrices))


def test_table_rejects_nonreciprocal_adjacency():
    from scipy import sparse

    up = sparse.csr_matrix([[True, True], [False, True]])
    with pytest.raises(ValueError, match="reciprocal"):
        CompatibilityTable((up,) * 4)
