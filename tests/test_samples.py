import numpy as np
from PIL import Image
import pytest

from wfc import ContradictionError, PixelOutputAdapter, RangeOutputAdapter, RangeRule, build_compatibility, extract_png, extract_sample, load_png, load_squish, reconstruct_input
from wfc.solvers import SOLVERS

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("filename", ["Chess.png", "Maze.png", "3Bricks.png", "Angular.png"])
def test_png_samples(sample_root, tmp_path, filename):
    path = sample_root / "samples/bitmaps" / filename
    if not path.exists(): pytest.skip("local PNG samples are not installed")
    lib = extract_png(path, periodic_input=True, augment_rot_reflect=True)
    np.testing.assert_array_equal(reconstruct_input(lib), load_png(path))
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


def test_large_squish_grid_with_five_cell_patches_stops_without_seed_retries(squish_sample, tmp_path):
    from wfc import generate

    lib = extract_sample(squish_sample, patch_size=5)
    table = build_compatibility(lib, RangeRule())
    result = generate(lib, table, tmp_path / "run", output_size=(64, 64),
                      seed=0, max_attempts=20)
    assert not result.complete and result.attempts == 1
    assert "changing the seed cannot help" in (result.output_dir / "generation_summary.txt").read_text()
    np.testing.assert_array_equal(
        np.loadtxt(result.output_dir / "input_grid.txt", dtype=int, ndmin=2), lib.source_grid,
    )


@pytest.mark.parametrize("augment", [False, True])
def test_layout_002_input_grid_fully_reconstructs_original(squish_sample, tmp_path, augment):
    from wfc import load_patches, reconstruct_input, save_input_grid, save_patches

    sample = load_squish(squish_sample)
    library = extract_sample(squish_sample, patch_size=3, augment_rot_reflect=augment)
    assert sample.motif.shape == (30, 31)
    assert library.source_grid.shape == (28, 29)
    assert library.K == (2179 if augment else 569)
    assert library.source_grid[0, :10].tolist() == (
        [0, 2, 4, 6, 8, 10, 8, 6, 12, 14] if augment else [0, 1, 2, 3, 4, 5, 4, 3, 6, 7]
    )
    save_patches(tmp_path / "patches.npz", library)
    save_input_grid(tmp_path / "input_grid.txt", library)
    saved = load_patches(tmp_path / "patches.npz")
    np.testing.assert_array_equal(np.loadtxt(tmp_path / "input_grid.txt", dtype=int), saved.source_grid)
    restored = reconstruct_input(saved)
    np.testing.assert_array_equal(restored.motif, sample.motif)
    np.testing.assert_array_equal(restored.widths, sample.widths)
    np.testing.assert_array_equal(restored.heights, sample.heights)


def test_squish_diversity_retains_exact_patch_dimensions(squish_sample, tmp_path):
    from wfc import RangeDiversityFilter, generate, load_grids, load_patches

    lib = extract_sample(squish_sample, augment_rot_reflect=True)
    table = build_compatibility(lib, RangeRule())
    result = generate(lib, table, tmp_path / "run", output_size=(16, 16), seed=0,
                      max_attempts=8, candidate_filter=RangeDiversityFilter(4, 4, True))
    assert result.complete
    saved = load_patches(result.output_dir / "patches.npz")
    assert saved.fingerprint == lib.fingerprint
    np.testing.assert_array_equal(saved.frequencies, lib.frequencies)
    grids, _ = load_grids(result.output_dir / "grids.npz", lib)
    adapter = RangeOutputAdapter()
    for grid in grids:
        table.validate_grid(grid)
        encoded = adapter.reconstruct(lib, grid)
        decoded = adapter.decode(encoded, lib.metadata)
        assert np.unique(decoded.motif, axis=0).shape[0] >= 4
        assert np.unique(decoded.motif, axis=1).shape[1] >= 4
        for y, x in np.ndindex(grid.shape):
            patch = lib.patterns[grid[y, x]]
            specified = patch[..., 1:] != 0
            np.testing.assert_array_equal(encoded[y:y + 3, x:x + 3, 1:][specified],
                                          patch[..., 1:][specified])
