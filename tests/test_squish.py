"""Squish geometry encoding, wildcard extraction and physical orientation."""

import numpy as np
import pytest

from wfc import (
    PatternLibrary, SquishGeometry, SquishOutputAdapter, SquishWildcardRule, build_compatibility, encode_squish,
    extract_squish, reconstruct_input, decode_squish,
)
from conftest import squish_library


def sample_arrays():
    return dict(
        motif=np.array([[0, 1, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0]], dtype=np.uint8),
        widths=np.array([10., 20., 10., 30.]),
        heights=np.array([5., 15., 5.]),
    )


@pytest.mark.parametrize("key,value,error", [
    ("motif", np.ones(3), "2D binary"),
    ("motif", np.empty((0, 4)), "2D binary"),
    ("motif", np.full((3, 4), 2), "2D binary"),
    ("motif", np.full((3, 4), np.nan), "2D binary"),
    ("widths", np.array([1., 2., 3.]), "columns"),
    ("heights", np.ones(4), "rows"),
    ("widths", np.ones((1, 4)), "1D vector"),
    ("widths", np.array([1., 2., 0., 4.]), "positive|finite|nonnegative"),
    ("heights", np.array([1., -2., 3.]), "positive|finite|nonnegative"),
    ("heights", np.array([1., np.nan, 3.]), "positive|finite|nonnegative"),
    ("widths", np.array([1., np.inf, 3., 4.]), "positive|finite|nonnegative"),
])
def test_invalid_squish_arrays(key, value, error, tmp_path):
    arrays = sample_arrays()
    arrays[key] = value
    with pytest.raises(ValueError, match=error):
        SquishGeometry(**arrays)


def test_exact_dimension_encoding_preserves_top_left_orientation(tmp_path):
    arrays = sample_arrays()
    arrays["widths"] = np.array([0.1, 0.10000000000000002, 0.1, 30.])
    sample = SquishGeometry(**arrays)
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
    sample = SquishGeometry(**sample_arrays())
    with pytest.raises(ValueError, match="at least 3 on each axis"):
        extract_squish(sample, patch_size=shape)


def test_mask_before_deduplication_counts_all_occurrences(tmp_path):
    sample = SquishGeometry(np.zeros((3, 5)), np.array([1., 2., 3.]),
                           np.array([5., 10., 10., 10., 20.]))
    library = extract_squish(sample)
    assert library.K == 1 and library.frequencies.tolist() == [3]
    assert library.overlap == (2, 2)
    patch = library.patterns[0]
    assert not patch[[0, -1], :, 1].any()
    assert not patch[:, [0, -1], 2].any()
    assert (patch[1:-1, :, 1] > 0).all()
    assert (patch[:, 1:-1, 2] > 0).all()


@pytest.mark.parametrize("shape,transforms", [((5, 5), 8), ((4, 5), 4)])
def test_squish_augmentation_swaps_dimension_meaning(shape, transforms):
    rng = np.random.default_rng(12)
    sample = SquishGeometry(rng.integers(0, 2, shape),
                           np.arange(1, shape[0] + 1, dtype=float),
                           np.arange(11, 11 + shape[1], dtype=float))
    lib = extract_squish(sample, patch_size=shape, augment_rot_reflect=True)
    assert lib.frequencies.sum() == transforms
    adapter = SquishOutputAdapter()

    def signature(motif, heights, widths):
        return motif.tobytes(), tuple(heights), tuple(widths)

    expected = set()
    h, w = sample.heights, sample.widths
    for k in (range(4) if shape[0] == shape[1] else (0, 2)):
        heights, widths = [(h, w), (w[::-1], h), (h[::-1], w[::-1]), (w, h[::-1])][k]
        motif = np.rot90(sample.motif, k)
        expected.add(signature(motif, np.pad(heights[1:-1], 1), np.pad(widths[1:-1], 1)))
        expected.add(signature(motif[:, ::-1], np.pad(heights[1:-1], 1), np.pad(widths[1:-1][::-1], 1)))
    actual = set()
    for patch in lib.patterns:
        decoded = decode_squish(patch, lib.metadata)
        actual.add(signature(decoded.motif, decoded.heights, decoded.widths))
    assert actual == expected
    # Structural squish constraints remain valid after every transform.
    build_compatibility(lib, SquishWildcardRule())


def test_extract_reconstruct_recovers_sample_interior_without_flipping():
    rng = np.random.default_rng(7)
    sample = SquishGeometry(rng.integers(0, 2, (6, 7)),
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
    build_compatibility(library, SquishWildcardRule()).validate_grid(grid)
    output = SquishOutputAdapter()
    decoded = decode_squish(output.reconstruct(library, grid), library.metadata)
    np.testing.assert_array_equal(decoded.motif, sample.motif)
    np.testing.assert_array_equal(decoded.heights, np.pad(sample.heights[1:-1], 1))
    np.testing.assert_array_equal(decoded.widths, np.pad(sample.widths[1:-1], 1))


def test_periodic_squish_extraction_counts_wrapped_windows():
    sample = SquishGeometry(**sample_arrays())
    library = extract_squish(sample, periodic_input=True)
    assert library.frequencies.sum() == sample.motif.size
    build_compatibility(library, SquishWildcardRule())


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("augment", [False, True])
@pytest.mark.parametrize("patch_size", [(3, 3), (3, 4), (4, 3)])
def test_full_squish_input_roundtrip_including_exact_boundary_dimensions(
    periodic, augment, patch_size, tmp_path,
):
    sample = SquishGeometry(
        np.random.default_rng(19).integers(0, 2, (5, 6)),
        np.array([341., 0.1, 0.10000000000000002, 3., 343.]),
        np.array([121., 7., 5., 7., 7., 123.]),
    )
    library = extract_squish(sample, patch_size=patch_size, periodic_input=periodic,
                             augment_rot_reflect=augment)
    encoded, _ = encode_squish(sample, shared_dimensions=augment and patch_size[0] == patch_size[1])
    if periodic:
        encoded = np.pad(encoded, [(0, n - 1) for n in patch_size] + [(0, 0)], mode="wrap")
    for y, x in np.ndindex(library.source_grid.shape):
        expected = encoded[y:y + patch_size[0], x:x + patch_size[1]].copy()
        expected[[0, -1], :, 1] = 0
        expected[:, [0, -1], 2] = 0
        np.testing.assert_array_equal(library.patterns[library.source_grid[y, x]], expected)
    build_compatibility(library, SquishWildcardRule()).validate_grid(library.source_grid)
    restored = reconstruct_input(library)
    np.testing.assert_array_equal(restored.motif, sample.motif)
    np.testing.assert_array_equal(restored.heights, sample.heights)
    np.testing.assert_array_equal(restored.widths, sample.widths)
    # Generated output retains the complete motif and dynamic outer dimensions.
    adapter = SquishOutputAdapter()
    decoded = decode_squish(adapter.reconstruct(library, library.source_grid), library.metadata)
    if not periodic:
        np.testing.assert_array_equal(decoded.motif, sample.motif)
        np.testing.assert_array_equal(decoded.heights, np.pad(sample.heights[1:-1], 1))
        np.testing.assert_array_equal(decoded.widths, np.pad(sample.widths[1:-1], 1))


@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_small_periodic_squish_input_reconstruction(shape):
    sample = SquishGeometry(np.arange(np.prod(shape)).reshape(shape) % 2,
                           np.arange(1, shape[0] + 1, dtype=float),
                           np.arange(11, shape[1] + 11, dtype=float))
    restored = reconstruct_input(extract_squish(sample, periodic_input=True, augment_rot_reflect=True))
    np.testing.assert_array_equal(restored.motif, sample.motif)
    np.testing.assert_array_equal(restored.heights, sample.heights)
    np.testing.assert_array_equal(restored.widths, sample.widths)


@pytest.mark.parametrize("boundary", [None, [1.], [1., 0.], [1., 2.]])
def test_source_reconstruction_rejects_missing_or_conflicting_squish_boundary(boundary):
    from dataclasses import replace

    library = extract_squish(SquishGeometry(**sample_arrays()), periodic_input=True)
    metadata = {**library.metadata, "source": {**library.metadata["source"], "boundary_widths": boundary}}
    with pytest.raises(ValueError, match="boundary_widths"):
        reconstruct_input(replace(library, metadata=metadata))


def test_bounding_boxes_default_to_top_left():
    geometry = SquishGeometry(np.array([[0, 1], [1, 0]]),
                             np.array([10., 20.]), np.array([3., 7.]))
    assert geometry.to_bbox_list() == [[3., 0., 10., 10.], [0., 10., 3., 30.]]
    assert geometry.to_bbox_list(origin="bottom-left") == [[0., 0., 3., 20.], [3., 20., 10., 30.]]


@pytest.mark.skipif(np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
                    reason="platform has no wider floating-point range")
@pytest.mark.parametrize("key", ["widths", "heights"])
@pytest.mark.parametrize("value", ["1e400", "1e-400"])
def test_dimensions_invalid_after_float64_conversion_are_rejected(key, value, tmp_path):
    import warnings

    arrays = sample_arrays()
    arrays[key] = np.full(arrays[key].shape, np.longdouble(value))
    assert np.isfinite(arrays[key]).all() and (arrays[key] > 0).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match=f"{key}.*representable as float64"):
            SquishGeometry(**arrays)


def test_smallest_positive_float64_dimension_is_preserved():
    value = np.nextafter(0., 1.)
    geometry = SquishGeometry(np.ones((1, 1)), np.array([value]), np.array([value]))
    assert geometry.heights[0] == geometry.widths[0] == value


@pytest.mark.parametrize("defect", ["motif", "row", "boundary", "mapping", "overlap"])
def test_invalid_squish_data(defect):
    lib = squish_library()
    pixels = lib.patterns.copy()
    heights = dict(lib.metadata["index_to_height"])
    kwargs = {}
    if defect == "motif": pixels[0, 0, 0, 0] = 2
    if defect == "row": pixels[0, 1, 0, 1] = 8
    if defect == "boundary": pixels[0, 0, :, 1] = 1
    if defect == "mapping": heights.clear()
    if defect == "overlap": kwargs["overlap"] = 1
    candidate = PatternLibrary(pixels, metadata={
        "encoding": "squish-geometry", "index_to_width": lib.metadata["index_to_width"],
        "index_to_height": heights,
    }, **kwargs)
    with pytest.raises(ValueError):
        if defect == "mapping":
            decode_squish(candidate.patterns[0], candidate.metadata)
        else:
            build_compatibility(candidate, SquishWildcardRule())
