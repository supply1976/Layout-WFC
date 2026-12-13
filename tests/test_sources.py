"""Portable patches and library-bound grids, independent of their application."""

from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest

from wfc import (
    PatternLibrary, PixelOutputAdapter, RangeRule, WFCSolverEnhanced,
    build_compatibility, extract_patches, extract_png, load_grids, load_patches,
    load_png, reconstruct_input, save_grids, save_input_grid, save_patches,
)
from conftest import range_library


@pytest.mark.parametrize("source", ["png", "range"])
def test_portable_library_preserves_tokens_weights_layout_and_solution(source, tmp_path):
    if source == "png":
        path = tmp_path / "sample.png"
        Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8)).save(path)
        library = extract_png(path, patch_size=(2, 3), periodic_input=True)
        rule = None
    else:
        library = range_library(3, 4)
        rule = RangeRule()
    library = replace(library, frequencies=np.arange(1, library.K + 1))
    path = tmp_path / "patches.npz"
    save_patches(path, library)
    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype.kind != "O" for key in archive.files)
        assert json.loads(archive["metadata"].item())["library"]["encoding"] in ("pixels", "range")
    loaded = load_patches(path)
    np.testing.assert_array_equal(loaded.patterns, library.patterns)
    np.testing.assert_array_equal(loaded.frequencies, library.frequencies)
    assert loaded.overlap == library.overlap
    assert loaded.metadata == library.metadata
    assert loaded.fingerprint == library.fingerprint
    np.testing.assert_array_equal(loaded.source_grid, library.source_grid)
    tables = [build_compatibility(lib, rule) for lib in (library, loaded)]
    assert all((a != b).nnz == 0 for a, b in zip(tables[0].matrices, tables[1].matrices))
    grids = [WFCSolverEnhanced(table, lib.frequencies).solve(2, 2, seed=0)
             for table, lib in zip(tables, (library, loaded))]
    np.testing.assert_array_equal(*grids)


def test_portable_patches_explicit_overlap_override(tmp_path):
    path = tmp_path / "patches.npz"
    library = PatternLibrary(np.zeros((1, 3, 4, 1), dtype=np.uint8), [3], overlap=(1, 2), metadata={"encoding": "pixels"})
    save_patches(path, library)
    loaded = load_patches(path)
    assert loaded.metadata["encoding"] == "pixels"
    assert loaded.overlap == (1, 2)
    assert load_patches(path, overlap=0).overlap == (0, 0)


def test_generic_extraction_does_not_assume_pixel_encoding(tmp_path):
    sample = np.full((3, 4, 5), 1000, dtype=np.uint16)
    library = extract_patches(sample, patch_size=2)
    assert library.patterns.shape == (1, 2, 2, 5)
    assert library.frequencies.tolist() == [6]
    assert library.metadata["augmentation"] is False
    assert "encoding" not in library.metadata
    np.testing.assert_array_equal(reconstruct_input(library), sample)
    path = tmp_path / "generic.npz"
    save_patches(path, library)
    loaded = load_patches(path)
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


@pytest.mark.parametrize("change", ["tokens", "order", "overlap"])
def test_saved_grids_reject_different_library(tmp_path, change):
    library = extract_patches(np.arange(20).reshape(4, 5), patch_size=2)
    path = tmp_path / "grids.npz"
    save_grids(path, [[[0, 1]]], [9], library)
    if change == "tokens":
        other = replace(library, patterns=library.patterns + 1)
    elif change == "order":
        other = replace(library, patterns=library.patterns[::-1])
    else:
        other = replace(library, overlap=(0, 0))
    with pytest.raises(ValueError, match="ordered patches/layout"):
        load_grids(path, other)


def test_saved_grid_binding_allows_weight_and_decoding_metadata_changes(tmp_path, independent_library):
    path = tmp_path / "grids.npz"
    save_grids(path, [[[0, 1, 2]]], [9], independent_library)
    changed = replace(independent_library, frequencies=[3, 2, 1], metadata={"encoding": "pixels"})
    grids, seeds = load_grids(path, changed)
    assert grids.tolist() == [[[0, 1, 2]]]
    assert seeds.tolist() == [9]


@pytest.mark.parametrize("field,value", [
    ("grids", np.array([[[100]]])),
    ("grids", np.array([[[0.5]]])),
    ("seeds", np.array([2**63], dtype=np.uint64)),
    ("seeds", np.array([1, 2])),
])
def test_malformed_saved_grids_rejected(tmp_path, independent_library, field, value):
    path = tmp_path / "grids.npz"
    save_grids(path, [[[0]]], [9], independent_library)
    with np.load(path) as archive:
        payload = dict(archive)
    payload[field] = value
    np.savez(path, **payload)
    with pytest.raises(ValueError):
        load_grids(path, independent_library)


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
    archive = tmp_path / "patches.npz"
    save_patches(archive, library)
    # An overlap override changes generation stride, never source positions.
    restored = load_patches(archive, overlap=(1, 1))
    np.testing.assert_array_equal(restored.source_grid, library.source_grid)
    np.testing.assert_array_equal(reconstruct_input(restored), load_png(path))
    text_path = tmp_path / "input_grid.txt"
    save_input_grid(text_path, restored)
    np.testing.assert_array_equal(np.loadtxt(text_path, dtype=int, ndmin=2), library.source_grid)
    assert restored.fingerprint in text_path.read_text()
    header = next(line for line in text_path.read_text().splitlines() if line.startswith("# library_metadata:"))
    assert json.loads(header.split(": ", 1)[1])["source"]["shape"] == list(pixels.shape)


def test_periodic_source_smaller_than_patch_and_non_native_dtype(tmp_path):
    sample = np.array([[1000, 2000]], dtype=">u2")
    library = extract_patches(sample, patch_size=(3, 4), periodic_input=True,
                              augment_rot_reflect=True)
    np.testing.assert_array_equal(reconstruct_input(library)[..., 0], sample)
    save_input_grid(tmp_path / "input_grid.txt", library)
    np.testing.assert_array_equal(
        np.loadtxt(tmp_path / "input_grid.txt", dtype=int, ndmin=2), library.source_grid,
    )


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
def test_patch_archive_rejects_invalid_source_grid(defect, tmp_path):
    library = extract_patches(np.arange(20).reshape(4, 5), patch_size=3)
    path = tmp_path / "patches.npz"
    save_patches(path, library)
    with np.load(path) as data:
        payload = dict(data)
    metadata = json.loads(payload["metadata"].item())
    if defect == "shape": payload["source_grid"] = library.source_grid[:1]
    if defect == "token": payload["source_grid"] = np.full_like(library.source_grid, library.K)
    if defect == "dtype": payload["source_grid"] = library.source_grid.astype(float)
    if defect == "metadata": del metadata["library"]["source"]
    if defect == "stride": metadata["library"]["source"]["stride"] = [2, 2]
    if defect == "periodic": metadata["library"]["source"]["periodic_input"] = "False"
    if defect == "scalar_shape": metadata["library"]["source"]["shape"] = 4
    if defect == "scalar_stride": metadata["library"]["source"]["stride"] = 1
    payload["metadata"] = np.array(json.dumps(metadata))
    np.savez(path, **payload)
    with pytest.raises(ValueError):
        load_patches(path)


def test_archive_without_source_positions_still_generates(tmp_path):
    from wfc import generate

    # Exactly the old schema: no optional source array or provenance metadata.
    path = tmp_path / "patches.npz"
    np.savez(path, patterns=np.zeros((1, 2, 2, 1), dtype=np.uint8), freqs=[1],
             overlap=[1, 1], metadata=np.array(json.dumps({"version": 1, "library": {}})))
    library = load_patches(path)
    assert library.source_grid is None
    messages = []
    result = generate(library, build_compatibility(library), tmp_path / "run",
                      seed=0, max_attempts=1, report=messages.append)
    assert result.complete and not (result.output_dir / "input_grid.txt").exists()
    assert any("no original input positions" in message for message in messages)
    with pytest.raises(ValueError, match="positions are unavailable"):
        reconstruct_input(library)
