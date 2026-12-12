import numpy as np
from PIL import Image
import pytest

from wfc import CompatibilityTable, ContradictionError, PatternLibrary, PNGRenderer, RangePatternRenderer
from wfc.pipeline import SOLVERS

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("filename", ["Chess.png", "Maze.png", "3Bricks.png", "Angular.png"])
def test_png_samples(sample_root, tmp_path, filename):
    path = sample_root / "samples" / filename
    if not path.exists(): pytest.skip("local PNG samples are not installed")
    lib = PatternLibrary.from_png(path, periodic_input=True, augment_rot_reflect=True)
    table = CompatibilityTable.build(lib)
    solver = SOLVERS["wfc_enhanced"](lib, table)
    for seed in range(20):
        try:
            grid = solver.solve(8, 8, seed=seed)
        except ContradictionError:
            continue
        table.validate_grid(grid)
        renderer = PNGRenderer(lib)
        pixels = renderer.grid_to_array(grid)
        for y, row in enumerate(grid):
            for x, token in enumerate(row):
                np.testing.assert_array_equal(pixels[y:y + 3, x:x + 3], lib.patterns[token])
        output = tmp_path / filename
        renderer.render(grid).save(output)
        with Image.open(output) as image:
            assert image.size == (10, 10)
            if filename == "3Bricks.png": assert image.mode == "RGB"
            if filename == "Angular.png": assert image.mode == "RGBA"
        break
    else:
        pytest.fail(f"no successful sample output for {filename}")


@pytest.fixture(scope="module")
def full_range():
    from conftest import ROOT
    path = ROOT / "input_samples/t5_128/encoded_patterns.npz"
    if not path.exists(): pytest.skip("local range archive is not installed")
    lib = PatternLibrary.from_npz(path)
    return lib, CompatibilityTable.build(lib)


@pytest.mark.parametrize("solver_name", list(SOLVERS))
def test_full_default_rank_all_solvers(full_range, solver_name, tmp_path):
    lib, table = full_range
    assert lib.K == 16387
    assert sum(t.nnz for t in table.matrices) == 7967640
    solver = SOLVERS[solver_name](lib, table)
    for seed in range(20):
        try:
            grid = solver.solve(4, 4, seed=seed)
        except ContradictionError:
            continue
        table.validate_grid(grid)
        renderer = RangePatternRenderer(lib.patterns, lib.index_to_width, lib.index_to_height)
        encoded = renderer.grid_to_encoded_pattern(grid)
        assert encoded.shape == (6, 6, 3)
        assert renderer.pattern_decode(encoded)[0].shape == (6, 6)
        np.savez_compressed(tmp_path / "output.npz", patterns=encoded[None], seeds=[seed])
        with np.load(tmp_path / "output.npz") as data:
            np.testing.assert_array_equal(data["patterns"][0], encoded)
        break
    else:
        pytest.fail(f"no successful default-rank output for {solver_name}")


@pytest.mark.parametrize("rank", ["3x4", "4x3"])
def test_rectangular_archive_ranks(sample_root, rank):
    path = sample_root / "input_samples/t5_128/encoded_patterns.npz"
    if not path.exists(): pytest.skip("local range archive is not installed")
    lib = PatternLibrary.from_npz(path, rank)
    # Pairwise verification on a subset; the synthetic tests ensure positive
    # matching examples for both rectangular orientations.
    small = PatternLibrary(lib.patterns[:30], mode="patterns", index_to_width=lib.index_to_width, index_to_height=lib.index_to_height)
    from test_compatibility import assert_reference
    assert_reference(small)
