import numpy as np
import pytest

from wfc import CompatibilityTable, PatternLibrary, RangeRule, build_compatibility
from conftest import range_library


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
def test_range_compatibility_matches_wildcard_overlap(shape):
    table = assert_reference(range_library(*shape), RangeRule())
    assert all(t.nnz > 0 for t in table.matrices)


def test_roundtrip_and_mismatch(tmp_path, independent_library):
    path = tmp_path / "compatibility.npz"
    table = build_compatibility(independent_library)
    table.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert all(data[k].dtype != object for k in data.files)
    restored = CompatibilityTable.load(path, independent_library)
    assert all((a != b).nnz == 0 for a, b in zip(table.matrices, restored.matrices))
    changed = PatternLibrary(independent_library.patterns[::-1])
    with pytest.raises(ValueError, match="does not match"):
        CompatibilityTable.load(path, changed)


def test_invalid_csr_rejected(tmp_path, independent_library):
    path = tmp_path / "bad.npz"
    table = build_compatibility(independent_library)
    table.save(path)
    with np.load(path) as data:
        payload = dict(data)
    payload["indices_0"] = payload["indices_0"].copy()
    payload["indices_0"][0] = independent_library.K
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="CSR"):
        CompatibilityTable.load(path, independent_library)


def test_same_patches_support_independent_rules_and_metadata():
    from dataclasses import replace

    library = range_library()
    standard = build_compatibility(library)
    special = build_compatibility(library, RangeRule())
    assert standard.rule_name == "overlap"
    assert special.rule_name == "range"
    assert any((a != b).nnz for a, b in zip(standard.matrices, special.matrices))
    without_metadata = replace(library, metadata={})
    repeated = build_compatibility(without_metadata, RangeRule())
    special.validate_library(without_metadata)
    assert all((a != b).nnz == 0 for a, b in zip(special.matrices, repeated.matrices))


@pytest.mark.parametrize("changed", ["name", "version", "parameters"])
def test_cache_binds_rule_identity(tmp_path, independent_library, changed):
    from types import SimpleNamespace
    from wfc import OverlapRule

    path = tmp_path / "compatibility.npz"
    table = build_compatibility(independent_library)
    table.save(path)
    expected = dict(name="overlap", version=1, parameters={})
    expected[changed] = {"name": "other", "version": 2, "parameters": {"tolerance": 1}}[changed]
    with pytest.raises(ValueError, match="rule does not match"):
        CompatibilityTable.load(path, independent_library, SimpleNamespace(**expected))
    assert CompatibilityTable.load(path, independent_library, OverlapRule()).rule == table.rule


def test_unsupported_cache_schema_rejected(tmp_path, independent_library):
    import json

    path = tmp_path / "compatibility.npz"
    build_compatibility(independent_library).save(path)
    with np.load(path) as archive:
        payload = dict(archive)
    metadata = json.loads(payload["metadata"].item())
    metadata["version"] = 999
    payload["metadata"] = json.dumps(metadata)
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="version; rebuild"):
        CompatibilityTable.load(path, independent_library)
