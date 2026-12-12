import numpy as np
import pytest

from wfc import CompatibilityTable, PatternLibrary
from conftest import range_library


def reference_match(a, b, direction, oy, ox):
    # Pairwise oracle deliberately does not use production edge/signature code.
    if direction == 0: return np.array_equal(a[:oy], b[len(b) - oy:])
    if direction == 2: return np.array_equal(a[len(a) - oy:], b[:oy])
    if direction == 1: return np.array_equal(a[:, a.shape[1] - ox:], b[:, :ox])
    return np.array_equal(a[:, :ox], b[:, b.shape[1] - ox:])


def assert_reference(lib):
    table = CompatibilityTable.build(lib)
    oy, ox = lib.overlap
    for i, a in enumerate(lib.patterns):
        for j, b in enumerate(lib.patterns):
            for d in range(4):
                if lib.mode == "png":
                    expected = reference_match(a, b, d, oy, ox)
                else:
                    expected = reference_match(a[..., 0], b[..., 0], d, oy, ox)
                    ia, ib = a[1:-1, 1:-1, 1:], b[1:-1, 1:-1, 1:]
                    if d in (0, 2) and oy == 2:
                        expected &= np.array_equal(ia[..., 1], ib[..., 1])
                    elif d in (1, 3) and ox == 2:
                        expected &= np.array_equal(ia[..., 0], ib[..., 0])
                    else:
                        expected &= reference_match(ia, ib, d, oy - 2, ox - 2)
                assert bool(table.matrices[d][i, j]) == expected
    return table


@pytest.mark.parametrize("shape, overlap", [((3, 3), (2, 2)), ((2, 3), (1, 2)), ((2, 3), (0, 0)), ((3, 2), (0, 1)), ((3, 4), (1, 2)), ((1, 1), (0, 0))])
def test_png_compatibility_reference(shape, overlap):
    rng = np.random.default_rng(0)
    sample = rng.integers(0, 2, (shape[0] + 2, shape[1] + 2, 1), dtype=np.uint8)
    patches = [sample[y:y + shape[0], x:x + shape[1]] for y in range(3) for x in range(3)]
    assert_reference(PatternLibrary(np.stack(patches), overlap=overlap))


@pytest.mark.parametrize("shape", [(3, 3), (3, 4), (4, 3), (4, 4), (5, 5)])
def test_range_compatibility_reference(shape):
    table = assert_reference(range_library(*shape))
    assert all(t.nnz > 0 for t in table.matrices)


def test_roundtrip_and_mismatch(tmp_path, independent_library):
    path = tmp_path / "compatibility.npz"
    table = CompatibilityTable.build(independent_library)
    table.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert all(data[k].dtype != object for k in data.files)
    restored = CompatibilityTable.load(path, independent_library)
    assert all((a != b).nnz == 0 for a, b in zip(table.matrices, restored.matrices))
    changed = PatternLibrary(independent_library.patterns[::-1])
    with pytest.raises(ValueError, match="does not match"):
        CompatibilityTable.load(path, changed)
    np.savez(path, allow=np.array([[set()]], dtype=object))
    with pytest.raises(ValueError, match="legacy"):
        CompatibilityTable.load(path, independent_library)


def test_invalid_csr_rejected(tmp_path, independent_library):
    path = tmp_path / "bad.npz"
    table = CompatibilityTable.build(independent_library)
    table.save(path)
    with np.load(path) as data:
        payload = dict(data)
    payload["indices_0"] = payload["indices_0"].copy()
    payload["indices_0"][0] = independent_library.K
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="CSR"):
        CompatibilityTable.load(path, independent_library)
