import numpy as np
from PIL import Image
import pytest

from wfc import PatternLibrary, PixelOutputAdapter, SquishOutputAdapter, SquishWildcardRule, build_compatibility, decode_squish
from conftest import squish_library, encode


@pytest.mark.parametrize("shape", [(1, 1), (1, 3), (3, 1), (3, 3)])
@pytest.mark.parametrize("patch", [(3, 3), (3, 4), (4, 3), (4, 4)])
def test_squish_reconstruction_and_dimension_consistency(shape, patch):
    lib = squish_library(*patch)
    grid = np.arange(9).reshape(3, 3)[:shape[0], :shape[1]]
    build_compatibility(lib, SquishWildcardRule()).validate_grid(grid)
    original_widths = dict(lib.metadata["index_to_width"])
    adapter = SquishOutputAdapter()
    output = adapter.reconstruct(lib, grid)
    ny, nx = patch
    assert output.shape == (ny + shape[0] - 1, nx + shape[1] - 1, 3)
    for y, row in enumerate(grid):
        for x, token in enumerate(row):
            np.testing.assert_array_equal(output[y:y + ny, x:x + nx, 0], lib.patterns[token, ..., 0])
            np.testing.assert_array_equal(output[y + 1:y + ny - 1, x + 1:x + nx - 1, 1:], lib.patterns[token, 1:-1, 1:-1, 1:])
    assert dict(lib.metadata["index_to_width"]) == original_widths
    assert adapter.decode(output, lib.metadata).pixels.shape == output.shape[:2]


def test_single_cell_bbox():
    pattern = encode(np.ones((3, 3), dtype=int), [1], [1])
    widths, heights = {1: 10}, {1: 20}
    decoded = decode_squish(pattern, dict(index_to_width=widths, index_to_height=heights))
    assert decoded.to_bbox_list() == [[0., 0., 10., 20.]]
    assert widths == {1: 10} and heights == {1: 20}


@pytest.mark.parametrize("shape, overlap", [((3, 4), (2, 3)), ((3, 4), (1, 2)), ((2, 3), (0, 0))])
def test_png_stride_and_overlap_reconstruction(tmp_path, shape, overlap):
    ny, nx = shape
    sy, sx = ny - overlap[0], nx - overlap[1]
    sample = np.arange((ny + sy) * (nx + 2 * sx), dtype=np.uint8).reshape(ny + sy, nx + 2 * sx, 1)
    patches = np.stack([sample[y * sy:y * sy + ny, x * sx:x * sx + nx] for y in range(2) for x in range(3)])
    lib = PatternLibrary(patches, overlap=overlap)
    output = PixelOutputAdapter()
    grid = np.arange(6).reshape(2, 3)
    pixels = output.decode(output.reconstruct(lib, grid), lib.metadata)
    np.testing.assert_array_equal(pixels.pixels, sample)
    output.export(pixels, 0, tmp_path)
    with Image.open(tmp_path / "images/image_seed0.png") as image:
        assert image.mode == "L"


def test_reject_negative_tokens_and_conflicting_overlaps():
    lib = PatternLibrary(np.stack([np.zeros((2, 2, 1), dtype=np.uint8), np.ones((2, 2, 1), dtype=np.uint8)]))
    output = PixelOutputAdapter()
    with pytest.raises(ValueError, match="token"):
        output.reconstruct(lib, [[-1]])
    with pytest.raises(ValueError, match="conflicting"):
        output.reconstruct(lib, [[0, 1]])


def test_shared_plots_can_be_closed(tmp_path):
    import matplotlib.pyplot as plt
    lib = squish_library()
    output = SquishOutputAdapter()
    decoded = output.decode(lib.patterns[0], lib.metadata)
    before = plt.get_fignums()
    assert output.render(decoded, 1, tmp_path) is None
    assert not list(tmp_path.iterdir())
    fig = output.render(decoded, 2, tmp_path, show_plots=True)
    plt.close(fig)
    assert plt.get_fignums() == before


def test_decode_rejects_context_ids_in_content():
    lib = squish_library()
    pattern = lib.patterns[0].copy()
    pattern[1, :, 1] = 0
    with pytest.raises(ValueError, match="positive inside"):
        SquishOutputAdapter().decode(pattern, lib.metadata)
