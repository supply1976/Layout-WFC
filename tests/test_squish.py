"""Squish geometry encoding, wildcard extraction and physical orientation."""

import numpy as np
import pytest

from wfc import (
    RangeGeometry, RangeOutputAdapter, RangeRule, build_compatibility, encode_squish,
    extract_sample, extract_squish, load_patches, load_squish, save_patches,
)
from wfc.cli import main


def sample_arrays():
    return dict(
        motif=np.array([[0, 1, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0]], dtype=np.uint8),
        widths=np.array([10., 20., 10., 30.]),
        heights=np.array([5., 15., 5.]),
    )


@pytest.mark.parametrize("key", ["motif", "widths", "heights"])
def test_missing_required_sample_keys(key, tmp_path, capsys):
    arrays = sample_arrays()
    del arrays[key]
    path = tmp_path / "sample.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=f"missing required keys: {key}"):
        load_squish(path)
    assert main(["generate", "--sample", str(path), "--rule", "range",
                 "--output-dir", str(tmp_path / "output")]) == 2
    assert key in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("key,value,error", [
    ("motif", np.ones(3), "2D binary"),
    ("motif", np.empty((0, 4)), "2D binary"),
    ("motif", np.full((3, 4), 2), "2D binary"),
    ("motif", np.full((3, 4), np.nan), "2D binary"),
    ("widths", np.array([1., 2., 3.]), "columns"),
    ("heights", np.ones(4), "rows"),
    ("widths", np.ones((1, 4)), "1D vector"),
    ("heights", np.array([1, 2, 3]), "positive floats"),
    ("widths", np.array([1., 2., 0., 4.]), "positive floats"),
    ("heights", np.array([1., -2., 3.]), "positive floats"),
    ("heights", np.array([1., np.nan, 3.]), "positive floats"),
    ("widths", np.array([1., np.inf, 3., 4.]), "positive floats"),
])
def test_invalid_squish_arrays(key, value, error, tmp_path):
    arrays = sample_arrays()
    arrays[key] = value
    path = tmp_path / "sample.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=error):
        extract_sample(path)


def test_exact_dimension_encoding_preserves_top_left_orientation(tmp_path):
    arrays = sample_arrays()
    arrays["widths"] = np.array([0.1, 0.10000000000000002, 0.1, 30.])
    path = tmp_path / "sample.npz"
    np.savez(path, **arrays)
    sample = load_squish(path)
    encoded, metadata = encode_squish(sample)
    assert encoded.shape == (3, 4, 3) and encoded.dtype.kind in "iu"
    np.testing.assert_array_equal(encoded[..., 0], arrays["motif"])
    np.testing.assert_array_equal(encoded[..., 1], [[1] * 4, [2] * 4, [1] * 4])
    np.testing.assert_array_equal(encoded[..., 2], [[1, 2, 1, 3]] * 3)
    assert metadata["origin"] == "top-left"
    assert set(metadata["index_to_width"]) == {1, 2, 3}
    assert set(metadata["index_to_height"]) == {1, 2}
    for y in range(3):
        for x in range(4):
            assert metadata["index_to_width"][encoded[y, x, 2]] == arrays["widths"][x]
            assert metadata["index_to_height"][encoded[y, x, 1]] == arrays["heights"][y]


@pytest.mark.parametrize("shape", [1, 2, (2, 3), (3, 2)])
def test_squish_minimum_patch_size(shape):
    sample = RangeGeometry(**sample_arrays())
    with pytest.raises(ValueError, match="at least 3 on each axis"):
        extract_squish(sample, patch_size=shape)


def test_mask_before_deduplication_counts_all_occurrences(tmp_path):
    sample = RangeGeometry(np.zeros((3, 5)), np.array([1., 2., 3.]),
                           np.array([5., 10., 10., 10., 20.]))
    library = extract_squish(sample)
    assert library.K == 1 and library.frequencies.tolist() == [3]
    assert library.overlap == (2, 2)
    patch = library.patterns[0]
    assert not patch[[0, -1], :, 1].any()
    assert not patch[:, [0, -1], 2].any()
    assert (patch[1:-1, :, 1] > 0).all()
    assert (patch[:, 1:-1, 2] > 0).all()
    path = tmp_path / "patches.npz"
    save_patches(path, library)
    restored = load_patches(path)
    assert restored.metadata == library.metadata
    np.testing.assert_array_equal(restored.patterns, library.patterns)
    np.testing.assert_array_equal(restored.frequencies, library.frequencies)


@pytest.mark.parametrize("shape,transforms", [((5, 5), 8), ((4, 5), 4)])
def test_squish_augmentation_swaps_dimension_meaning(shape, transforms):
    rng = np.random.default_rng(12)
    sample = RangeGeometry(rng.integers(0, 2, shape),
                           np.arange(1, shape[0] + 1, dtype=float),
                           np.arange(11, 11 + shape[1], dtype=float))
    lib = extract_squish(sample, patch_size=shape, augment_rot_reflect=True)
    assert lib.frequencies.sum() == transforms
    adapter = RangeOutputAdapter()

    def signature(motif, heights, widths):
        return motif.tobytes(), tuple(heights), tuple(widths)

    expected = set()
    h, w = sample.heights, sample.widths
    for k in (range(4) if shape[0] == shape[1] else (0, 2)):
        heights, widths = [(h, w), (w[::-1], h), (h[::-1], w[::-1]), (w, h[::-1])][k]
        motif = np.rot90(sample.motif, k)
        expected.add(signature(motif[1:-1, 1:-1], heights[1:-1], widths[1:-1]))
        expected.add(signature(motif[1:-1, 1:-1][:, ::-1], heights[1:-1], widths[1:-1][::-1]))
    actual = set()
    for patch in lib.patterns:
        decoded = adapter.decode(patch, lib.metadata)
        actual.add(signature(decoded.motif, decoded.heights, decoded.widths))
    assert actual == expected
    # Structural range constraints remain valid after every transform.
    build_compatibility(lib, RangeRule())


def test_extract_reconstruct_recovers_sample_interior_without_flipping():
    rng = np.random.default_rng(7)
    sample = RangeGeometry(rng.integers(0, 2, (6, 7)),
                           np.array([5., 10., 20., 10., 30., 5.]),
                           np.array([7., 14., 21., 28., 14., 35., 7.]))
    library = extract_squish(sample)
    raw, _ = encode_squish(sample)
    tokens = {patch.tobytes(): i for i, patch in enumerate(library.patterns)}
    grid = np.empty((4, 5), dtype=int)
    for y, x in np.ndindex(grid.shape):
        patch = raw[y:y + 3, x:x + 3].copy()
        patch[[0, -1], :, 1] = 0
        patch[:, [0, -1], 2] = 0
        grid[y, x] = tokens[patch.tobytes()]
    build_compatibility(library, RangeRule()).validate_grid(grid)
    output = RangeOutputAdapter()
    decoded = output.decode(output.reconstruct(library, grid), library.metadata)
    np.testing.assert_array_equal(decoded.motif, sample.motif[1:-1, 1:-1])
    np.testing.assert_array_equal(decoded.heights, sample.heights[1:-1])
    np.testing.assert_array_equal(decoded.widths, sample.widths[1:-1])


def test_periodic_squish_extraction_counts_wrapped_windows():
    sample = RangeGeometry(**sample_arrays())
    library = extract_squish(sample, periodic_input=True)
    assert library.frequencies.sum() == sample.motif.size
    build_compatibility(library, RangeRule())


def test_bounding_boxes_default_to_top_left():
    geometry = RangeGeometry(np.array([[0, 1], [1, 0]]),
                             np.array([10., 20.]), np.array([3., 7.]))
    assert geometry.to_bbox_list() == [[3., 0., 10., 10.], [0., 10., 3., 30.]]
    assert geometry.to_bbox_list(origin="bottom-left") == [[0., 0., 3., 20.], [3., 20., 10., 30.]]


@pytest.mark.parametrize("shape", [(3, 3), (3, 4), (4, 3), (5, 5)])
def test_range_rule_matches_direct_wildcard_overlap(shape):
    rng = np.random.default_rng(19)
    sample = RangeGeometry(rng.integers(0, 2, (shape[0] + 2, shape[1] + 2)),
                           rng.integers(1, 4, shape[0] + 2).astype(float),
                           rng.integers(1, 4, shape[1] + 2).astype(float))
    library = extract_squish(sample, patch_size=shape)
    table = build_compatibility(library, RangeRule())
    matches = 0
    for i, a in enumerate(library.patterns):
        for j, b in enumerate(library.patterns):
            # Compare actual overlapping cells, ignoring zeros only in dimension channels.
            regions = [(a[:-1], b[1:]), (a[:, 1:], b[:, :-1]),
                       (a[1:], b[:-1]), (a[:, :-1], b[:, 1:])]
            for direction, (left, right) in enumerate(regions):
                specified = (left[..., 1:] != 0) & (right[..., 1:] != 0)
                expected = (np.array_equal(left[..., 0], right[..., 0]) and
                            np.array_equal(left[..., 1:][specified], right[..., 1:][specified]))
                assert bool(table.matrices[direction][i, j]) == expected
                matches += expected
    assert matches > 0


@pytest.mark.skipif(np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
                    reason="platform has no wider floating-point range")
@pytest.mark.parametrize("key", ["widths", "heights"])
@pytest.mark.parametrize("value", ["1e400", "1e-400"])
def test_dimensions_invalid_after_float64_conversion_are_rejected(key, value, tmp_path):
    import warnings

    arrays = sample_arrays()
    arrays[key] = np.full(arrays[key].shape, np.longdouble(value))
    assert np.isfinite(arrays[key]).all() and (arrays[key] > 0).all()
    path = tmp_path / "sample.npz"
    np.savez(path, **arrays)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match=f"{key}.*representable as float64"):
            RangeGeometry(**arrays)
        with pytest.raises(ValueError, match=f"{key}.*representable as float64"):
            load_squish(path)


def test_smallest_positive_float64_dimension_is_preserved():
    value = np.nextafter(0., 1.)
    geometry = RangeGeometry(np.ones((1, 1)), np.array([value]), np.array([value]))
    assert geometry.heights[0] == geometry.widths[0] == value
