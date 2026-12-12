import numpy as np
from PIL import Image
import pytest

from wfc import PatternLibrary
from conftest import range_library


def test_extraction_frequencies_and_periodic_input(tmp_path):
    path = tmp_path / "sample.png"
    Image.fromarray(np.array([[0, 1], [0, 1]], dtype=np.uint8)).save(path)
    lib = PatternLibrary.from_png(path, patch_size=1)
    assert lib.K == 2
    assert lib.frequencies.tolist() == [2, 2]
    assert PatternLibrary.from_png(path, patch_size=3, periodic_input=True).frequencies.sum() == 4
    with pytest.raises(ValueError, match="exceeds"):
        PatternLibrary.from_png(path, patch_size=3)


@pytest.mark.parametrize("shape, transforms", [((2, 3), 4), ((3, 3), 8)])
def test_augmentation_preserves_patch_shape_and_pixels(tmp_path, shape, transforms):
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    path = tmp_path / "sample.png"
    Image.fromarray(pixels).save(path)
    lib = PatternLibrary.from_png(path, patch_size=shape, augment_rot_reflect=True)
    rotations = range(4) if shape[0] == shape[1] else (0, 2)
    expected = {p.tobytes() for k in rotations for p in (np.rot90(pixels, k), np.flip(np.rot90(pixels, k), axis=1))}
    assert {p.tobytes() for p in lib.patterns} == expected
    assert lib.frequencies.sum() == transforms


@pytest.mark.parametrize("transparent", [False, True])
def test_palette_colors_and_alpha(tmp_path, transparent):
    image = Image.new("P", (1, 1))
    image.putpalette([80, 120, 160] + [0] * 765)
    path = tmp_path / "palette.png"
    image.save(path, **({"transparency": 0} if transparent else {}))
    lib = PatternLibrary.from_png(path, patch_size=1)
    assert lib.patterns[0, 0, 0].tolist() == ([80, 120, 160, 0] if transparent else [80, 120, 160])


@pytest.mark.parametrize("frequencies", [[0], [-1], [np.nan], [np.inf], [1, 2]])
def test_invalid_frequencies(frequencies):
    with pytest.raises(ValueError, match="frequencies"):
        PatternLibrary(np.zeros((1, 1, 1, 1), dtype=np.uint8), frequencies)


@pytest.mark.parametrize("overlap", [-1, 2, (0, 2), (0.5, 1), (1,)])
def test_invalid_overlap(overlap):
    with pytest.raises(ValueError):
        PatternLibrary(np.zeros((1, 2, 2, 1), dtype=np.uint8), overlap=overlap)


def test_library_copies_inputs():
    pixels = np.zeros((1, 1, 1, 1), dtype=np.uint8)
    freq = np.ones(1)
    lib = PatternLibrary(pixels, freq)
    before = lib.fingerprint
    pixels[:] = 5
    freq[:] = 9
    assert lib.patterns.item() == 0
    assert lib.frequencies.item() == 1
    assert lib.fingerprint == before
    with pytest.raises(ValueError):
        lib.patterns[:] = 7


def test_range_archive_validation(tmp_path):
    lib = range_library(3, 4)
    path = tmp_path / "patterns.npz"
    np.savez(path, rank={"patterns": lib.patterns}, index_to_width=dict(lib.index_to_width), index_to_height=dict(lib.index_to_height))
    loaded = PatternLibrary.from_npz(path, "rank")
    assert loaded.frequencies.tolist() == [1] * lib.K
    assert loaded.fingerprint == lib.fingerprint
    with pytest.raises(ValueError, match="available: rank"):
        PatternLibrary.from_npz(path, "missing")
    np.savez(path, rank={"patterns": lib.patterns})
    with pytest.raises(ValueError, match="archive"):
        PatternLibrary.from_npz(path, "rank")


@pytest.mark.parametrize("entry", [3, np.array([1, 2]), "invalid"])
def test_malformed_rank_entries(tmp_path, entry):
    path = tmp_path / "invalid.npz"
    np.savez(path, rank=entry)
    with pytest.raises(ValueError, match="dictionary"):
        PatternLibrary.from_npz(path, "rank")


def test_npy_disguised_as_npz(tmp_path):
    path = tmp_path / "invalid.npz"
    with path.open("wb") as file:
        np.save(file, np.arange(3))
    with pytest.raises(ValueError, match="NPZ archive"):
        PatternLibrary.from_npz(path)


@pytest.mark.parametrize("defect", ["motif", "row", "boundary", "mapping", "overlap"])
def test_invalid_range_data(defect):
    lib = range_library()
    pixels = lib.patterns.copy()
    heights = dict(lib.index_to_height)
    kwargs = {}
    if defect == "motif": pixels[0, 0, 0, 0] = 2
    if defect == "row": pixels[0, 1, 0, 1] = 8
    if defect == "boundary": pixels[0, 0, :, 1] = 1
    if defect == "mapping": heights.clear()
    if defect == "overlap": kwargs["overlap"] = 1
    with pytest.raises(ValueError):
        PatternLibrary(pixels, mode="patterns", index_to_width=lib.index_to_width, index_to_height=heights, **kwargs)
