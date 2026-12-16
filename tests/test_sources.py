"""In-memory source extraction and provenance, independent of applications."""

from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from wfc import (
    PatternLibrary, PixelOutputAdapter, WFCSolverEnhanced,
    build_compatibility, extract_patches, extract_png, load_png, reconstruct_input,
)


def test_generic_extraction_does_not_assume_pixel_encoding(tmp_path):
    sample = np.full((3, 4, 5), 1000, dtype=np.uint16)
    library = extract_patches(sample, patch_size=2)
    assert library.patterns.shape == (1, 2, 2, 5)
    assert library.frequencies.tolist() == [6]
    assert library.metadata["augmentation"] is False
    assert "encoding" not in library.metadata
    np.testing.assert_array_equal(reconstruct_input(library), sample)
    loaded = library
    table = build_compatibility(loaded)
    grid = WFCSolverEnhanced(table).solve(3, 4)
    reconstructed = PixelOutputAdapter().reconstruct(loaded, grid)
    assert reconstructed.shape == (4, 5, 5)
    with pytest.raises(ValueError, match="8-bit pixels"):
        PixelOutputAdapter().decode(reconstructed, loaded.metadata)


def test_metadata_is_a_detached_immutable_json_copy():
    metadata = {"index_to_width": {1: np.float64(10)}, "nested": [{"value": 2}]}
    library = PatternLibrary(np.zeros((1, 1, 1, 1), dtype=int), metadata=metadata)
    metadata["index_to_width"][1] = 99
    metadata["nested"][0]["value"] = 7
    assert library.metadata["index_to_width"]["1"] == 10
    assert library.metadata["nested"][0]["value"] == 2
    with pytest.raises(TypeError):
        library.metadata["index_to_width"]["1"] = 20


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("augment", [False, True])
@pytest.mark.parametrize("patch_size", [(3, 3), (2, 4)])
def test_png_source_grid_roundtrip_uses_original_orientation_and_stride_one(
    periodic, augment, patch_size, tmp_path,
):
    # Symmetric/repeated windows deliberately collide with augmented variants.
    pixels = np.array([[0, 0, 255, 0, 255], [255, 0, 255, 255, 0],
                       [0, 255, 0, 0, 255], [0, 0, 255, 0, 255]], dtype=np.uint8)
    path = tmp_path / "sample.png"
    Image.fromarray(pixels).save(path)
    library = extract_png(path, patch_size=patch_size, overlap=0,
                          periodic_input=periodic, augment_rot_reflect=augment)
    expected_shape = pixels.shape if periodic else tuple(
        s - n + 1 for s, n in zip(pixels.shape, patch_size)
    )
    assert library.source_grid.shape == expected_shape
    assert library.metadata["source"]["stride"] == (1, 1)
    padded = np.pad(pixels, [(0, n - 1) for n in patch_size], mode="wrap") if periodic else pixels
    for y, x in np.ndindex(expected_shape):
        np.testing.assert_array_equal(
            library.patterns[library.source_grid[y, x], ..., 0],
            padded[y:y + patch_size[0], x:x + patch_size[1]],
        )
    restored = replace(library, overlap=(1, 1))
    np.testing.assert_array_equal(restored.source_grid, library.source_grid)
    np.testing.assert_array_equal(reconstruct_input(restored), load_png(path))


def test_periodic_source_smaller_than_patch_and_non_native_dtype(tmp_path):
    sample = np.array([[1000, 2000]], dtype=">u2")
    library = extract_patches(sample, patch_size=(3, 4), periodic_input=True,
                              augment_rot_reflect=True)
    np.testing.assert_array_equal(reconstruct_input(library)[..., 0], sample)


def test_source_grid_is_detached_immutable_and_does_not_change_fingerprint():
    library = extract_patches(np.arange(20).reshape(4, 5), patch_size=3)
    grid = library.source_grid.copy()
    copied = replace(library, source_grid=grid)
    grid[:] = 0
    np.testing.assert_array_equal(copied.source_grid, library.source_grid)
    with pytest.raises(ValueError):
        copied.source_grid[:] = 0
    bare = PatternLibrary(library.patterns, library.frequencies, library.overlap)
    assert bare.fingerprint == library.fingerprint
    assert replace(library, frequencies=np.ones(library.K)).fingerprint == library.fingerprint


@pytest.mark.parametrize("defect", ["shape", "token", "dtype", "metadata", "stride", "periodic", "scalar_shape", "scalar_stride"])
def test_invalid_source_grid_is_rejected(defect):
    library = extract_patches(np.arange(20).reshape(4, 5), patch_size=3)
    source = dict(library.metadata["source"])
    metadata = {**library.metadata, "source": source}
    grid = library.source_grid
    if defect == "shape": grid = grid[:1]
    if defect == "token": grid = np.full_like(grid, library.K)
    if defect == "dtype": grid = grid.astype(float)
    if defect == "metadata": del metadata["source"]
    if defect == "stride": source["stride"] = [2, 2]
    if defect == "periodic": source["periodic_input"] = "False"
    if defect == "scalar_shape": source["shape"] = 4
    if defect == "scalar_stride": source["stride"] = 1
    with pytest.raises(ValueError):
        replace(library, metadata=metadata, source_grid=grid)
