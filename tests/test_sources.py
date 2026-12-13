"""Portable patches and library-bound grids, independent of their application."""

from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest

from wfc import (
    PatternLibrary, PixelOutputAdapter, RangeRule, WFCSolverEnhanced,
    build_compatibility, extract_patches, extract_png, load_grids, load_patches,
    save_grids, save_patches,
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
    assert library.metadata == {"augmentation": False}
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
