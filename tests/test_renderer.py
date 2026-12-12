import numpy as np
import pytest

from wfc import CompatibilityTable, PatternLibrary, PNGRenderer, RangePatternRenderer
from conftest import range_library, encode


@pytest.mark.parametrize("shape", [(1, 1), (1, 3), (3, 1), (3, 3)])
@pytest.mark.parametrize("patch", [(3, 3), (3, 4), (4, 3), (4, 4)])
def test_range_reconstruction_and_dimension_consistency(shape, patch):
    lib = range_library(*patch)
    # Fixture token ordering is a known valid 3x3 arrangement of source windows.
    grid = np.arange(9).reshape(3, 3)[:shape[0], :shape[1]]
    table = CompatibilityTable.build(lib)
    table.validate_grid(grid)
    original_widths = dict(lib.index_to_width)
    renderer = RangePatternRenderer(lib.patterns, lib.index_to_width, lib.index_to_height)
    output = renderer.grid_to_encoded_pattern(grid)
    ny, nx = patch
    assert output.shape == (ny + shape[0] - 1, nx + shape[1] - 1, 3)
    for y, row in enumerate(grid):
        for x, token in enumerate(row):
            np.testing.assert_array_equal(output[y:y + ny, x:x + nx, 0], lib.patterns[token, ..., 0])
            np.testing.assert_array_equal(output[y + 1:y + ny - 1, x + 1:x + nx - 1, 1:], lib.patterns[token, 1:-1, 1:-1, 1:])
    assert dict(lib.index_to_width) == original_widths


def test_single_cell_bbox():
    pattern = encode(np.ones((3, 3), dtype=int), [1], [1])
    widths, heights = {1: 10}, {1: 20}
    renderer = RangePatternRenderer([pattern], widths, heights)
    assert renderer.pattern_to_bbox_list(pattern) == [[0., 0., 10., 20.]]
    assert widths == {1: 10} and heights == {1: 20}


@pytest.mark.parametrize("shape, overlap", [((3, 4), (2, 3)), ((3, 4), (1, 2)), ((2, 3), (0, 0))])
def test_png_stride_and_overlap_reconstruction(shape, overlap):
    ny, nx = shape
    sy, sx = ny - overlap[0], nx - overlap[1]
    sample = np.arange((ny + sy) * (nx + 2 * sx), dtype=np.uint8).reshape(ny + sy, nx + 2 * sx, 1)
    patches = np.stack([sample[y * sy:y * sy + ny, x * sx:x * sx + nx] for y in range(2) for x in range(3)])
    lib = PatternLibrary(patches, overlap=overlap)
    renderer = PNGRenderer(lib)
    grid = np.arange(6).reshape(2, 3)
    np.testing.assert_array_equal(renderer.grid_to_array(grid), sample)
    assert renderer.render(grid).mode == "L"


def test_reject_negative_tokens_and_conflicting_overlaps():
    lib = PatternLibrary(np.stack([np.zeros((2, 2, 1), dtype=np.uint8), np.ones((2, 2, 1), dtype=np.uint8)]))
    renderer = PNGRenderer(lib)
    with pytest.raises(ValueError, match="token"):
        renderer.render([[-1]])
    with pytest.raises(ValueError, match="conflicting"):
        renderer.render([[0, 1]])


def test_range_plots_can_be_closed(tmp_path):
    import matplotlib.pyplot as plt
    lib = range_library()
    renderer = RangePatternRenderer(lib.patterns, lib.index_to_width, lib.index_to_height)
    before = plt.get_fignums()
    fig, _ = renderer.plot_output_pattern(lib.patterns[0], 1, tmp_path)
    plt.close(fig)
    assert (tmp_path / "pattern_seed1.png").is_file()
    fig, _ = renderer.plot_input_patterns_mxn([[0]])
    plt.close(fig)
    assert plt.get_fignums() == before


def test_plot_save_failure_closes_figure(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    lib = range_library()
    renderer = RangePatternRenderer(lib.patterns, lib.index_to_width, lib.index_to_height)
    before = plt.get_fignums()

    def fail_save(*args, **kwargs):
        raise OSError("disk failure")

    monkeypatch.setattr(Figure, "savefig", fail_save)
    with pytest.raises(OSError, match="disk failure"):
        renderer.plot_output_pattern(lib.patterns[0], 0, tmp_path)
    assert plt.get_fignums() == before


def test_decode_rejects_context_ids_in_content():
    lib = range_library()
    renderer = RangePatternRenderer(lib.patterns, lib.index_to_width, lib.index_to_height)
    pattern = lib.patterns[0].copy()
    pattern[1, :, 1] = 0
    with pytest.raises(ValueError, match="positive inside"):
        renderer.pattern_decode(pattern)
