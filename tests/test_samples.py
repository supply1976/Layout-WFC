import numpy as np
from PIL import Image
import pytest

from wfc import ContradictionError, PatternLibrary, PixelOutputAdapter, RangeOutputAdapter, RangeRule, build_compatibility, extract_png, extract_sample, load_squish
from wfc.solvers import SOLVERS

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("filename", ["Chess.png", "Maze.png", "3Bricks.png", "Angular.png"])
def test_png_samples(sample_root, tmp_path, filename):
    path = sample_root / "samples/bitmaps" / filename
    if not path.exists(): pytest.skip("local PNG samples are not installed")
    lib = extract_png(path, periodic_input=True, augment_rot_reflect=True)
    table = build_compatibility(lib)
    solver = SOLVERS["wfc_enhanced"](table, lib.frequencies)
    for seed in range(20):
        try:
            grid = solver.solve(8, 8, seed=seed)
        except ContradictionError:
            continue
        table.validate_grid(grid)
        adapter = PixelOutputAdapter()
        pixels = adapter.reconstruct(lib, grid)
        for y, row in enumerate(grid):
            for x, token in enumerate(row):
                np.testing.assert_array_equal(pixels[y:y + 3, x:x + 3], lib.patterns[token])
        output = tmp_path / filename
        Image.fromarray(adapter.decode(pixels, lib.metadata)).save(output)
        with Image.open(output) as image:
            assert image.size == (10, 10)
            if filename == "3Bricks.png": assert image.mode == "RGB"
            if filename == "Angular.png": assert image.mode == "RGBA"
        break
    else:
        pytest.fail(f"no successful sample output for {filename}")


@pytest.fixture(scope="module")
def squish_sample():
    from conftest import ROOT
    path = ROOT / "samples/squish_patterns/layout_002.npz"
    if not path.exists():
        pytest.skip("local squish sample is not installed")
    return path


@pytest.fixture(scope="module")
def full_range(squish_sample):
    lib = extract_sample(squish_sample)
    sample = load_squish(squish_sample)
    assert lib.frequencies.sum() == (sample.motif.shape[0] - 2) * (sample.motif.shape[1] - 2)
    return lib, build_compatibility(lib, RangeRule())


@pytest.mark.parametrize("solver_name", list(SOLVERS))
def test_squish_sample_all_solvers(full_range, solver_name, tmp_path):
    lib, table = full_range
    solver = SOLVERS[solver_name](table, lib.frequencies)
    for seed in range(20):
        try:
            grid = solver.solve(4, 4, seed=seed)
        except ContradictionError:
            continue
        table.validate_grid(grid)
        adapter = RangeOutputAdapter()
        encoded = adapter.reconstruct(lib, grid)
        assert encoded.shape == (6, 6, 3)
        geometry = adapter.decode(encoded, lib.metadata)
        assert geometry.motif.shape == (4, 4)
        adapter.export(geometry, seed, tmp_path)
        loaded = load_squish(tmp_path / f"squish_patterns/pattern_seed{seed}.npz")
        np.testing.assert_array_equal(loaded.motif, geometry.motif)
        np.testing.assert_array_equal(loaded.widths, geometry.widths)
        np.testing.assert_array_equal(loaded.heights, geometry.heights)
        break
    else:
        pytest.fail(f"no successful squish output for {solver_name}")


@pytest.mark.parametrize("shape", [(3, 4), (4, 3)])
def test_rectangular_squish_patches(squish_sample, shape):
    lib = extract_sample(squish_sample, patch_size=shape)
    small = PatternLibrary(lib.patterns[:30], metadata=lib.metadata)
    from test_compatibility import assert_reference
    assert_reference(small, RangeRule())
