"""Geometry-level checks for the standalone converter (optional KLayout dependency)."""

from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np
from PIL import Image, PngImagePlugin
import pytest

db = pytest.importorskip("klayout.db")
SCRIPT = Path(__file__).resolve().parents[1] / "utility" / "squish_png_gds.py"
spec = importlib.util.spec_from_file_location("squish_png_gds", SCRIPT)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


def write_png(path, motif, widths, heights, **changes):
    metadata = dict(schema="squish-geometry", version=1, unit="nm", origin="top-left",
                    widths=widths, heights=heights)
    metadata.update(changes)
    info = PngImagePlugin.PngInfo()
    info.add_itxt("wfc_geometry", json.dumps(metadata))
    Image.fromarray(np.asarray(motif, dtype=bool)).save(path, pnginfo=info)
    return path


def read_gds(path, *, layer=(0, 0), cell="TOP"):
    layout = db.Layout()
    layout.read(str(path))
    region = db.Region(layout.cell(cell).begin_shapes_rec(layout.layer(*layer))).merged()
    return layout, region


def normalized(region, dbu):
    box = region.bbox()
    # Fixtures use DBUs that are integer multiples of 0.25 nm.
    return region.moved(-box.left, -box.bottom).transformed(db.ICplxTrans(dbu / 0.00025, 0, False, 0, 0))


def assert_padded_png(path):
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">BB", raw[24:26]) == (1, 0)  # grayscale, one bit
    with Image.open(path) as image:
        assert image.mode == "1"
        motif = np.asarray(image).copy()
        metadata = json.loads(image.text["wfc_geometry"])
    assert metadata["schema"] == "squish-geometry"
    assert metadata["version"] == 1
    assert metadata["unit"] == "nm"
    assert metadata["origin"] == "top-left"
    assert len(metadata["widths"]) == motif.shape[1]
    assert len(metadata["heights"]) == motif.shape[0]
    assert not motif[[0, -1], :].any()
    assert not motif[:, [0, -1]].any()
    for name in ("widths", "heights"):
        assert metadata[name][0] == metadata[name][-1] == 0
        assert all(value > 0 for value in metadata[name][1:-1])
    return motif, metadata


@pytest.mark.integration
def test_layout_002_standalone_cli_roundtrip(tmp_path):
    source = SCRIPT.parents[1] / "samples/squish_patterns/layout_002.png"
    if not source.exists():
        pytest.skip("optional layout_002.png is unavailable")
    script = tmp_path / SCRIPT.name
    shutil.copyfile(SCRIPT, script)
    first, png, second = tmp_path / "first.gds", tmp_path / "roundtrip.png", tmp_path / "second.gds"
    for command, input_path, output in [("png2gds", source, first), ("gds2png", first, png), ("png2gds", png, second)]:
        result = subprocess.run([sys.executable, str(script), command, str(input_path), "--output", str(output)],
                                cwd=tmp_path, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert "1 nm (0.001 um)" in result.stdout
        assert "Layer/datatype: 0/0" in result.stdout
    motif, metadata = assert_padded_png(png)
    assert motif.shape == (30, 31)
    assert sum(metadata["widths"]) == sum(metadata["heights"]) == 1364
    with Image.open(source) as image:
        np.testing.assert_array_equal(motif, np.asarray(image))
    before, reference = read_gds(first)
    after, actual = read_gds(second)
    assert (normalized(reference, before.dbu) ^ normalized(actual, after.dbu)).is_empty()
    assert actual.bbox().left == actual.bbox().bottom == 50


def test_asymmetric_orientation_decimal_gcd_and_partial_dynamic_boundary(tmp_path):
    source = write_png(tmp_path / "source.png", [[1, 1, 0], [1, 0, 1]], [0, 1.5, 2.25], [0.5, 1.25])
    output = tmp_path / "geometry.gds"
    report = converter.png2gds(source, output, layer=(7, 2), cell_name="ASYMMETRIC")
    layout, region = read_gds(output, layer=(7, 2), cell="ASYMMETRIC")
    assert layout.dbu == pytest.approx(0.00025)
    # The dynamic left column becomes 50 nm (200 DBUs). Other dimensions
    # retain their exact quarter-nanometer coordinates and top-left orientation.
    expected = (db.Region(db.Box(0, 0, 200, 7)) + db.Region(db.Box(200, 5, 206, 7))
                + db.Region(db.Box(206, 0, 215, 5)))
    assert (region ^ expected).is_empty()
    assert report["Dynamic boundaries assigned 50 nm"] == "left"
    png = tmp_path / "restored.png"
    converter.gds2png(output, png)
    restored, metadata = assert_padded_png(png)
    np.testing.assert_array_equal(restored[1:-1, 1:-1], [[1, 1, 0], [1, 0, 1]])
    assert metadata["widths"] == [0, 50, 1.5, 2.25, 0]
    assert metadata["heights"] == [0, 0.5, 1.25, 0]


@pytest.mark.parametrize("widths,heights,side,size", [
    ([0, 1, 1], [1, 1, 1], "left", (52, 3)),
    ([1, 1, 0], [1, 1, 1], "right", (52, 3)),
    ([1, 1, 1], [0, 1, 1], "top", (3, 52)),
    ([1, 1, 1], [1, 1, 0], "bottom", (3, 52)),
    ([0, 3, 7], [11, 5, 0], "bottom, left", (60, 66)),
    ([2, 3, 5], [7, 11, 13], "none", (10, 31)),
])
def test_only_zero_dimensions_receive_50nm_halo(tmp_path, widths, heights, side, size):
    source = write_png(tmp_path / "source.png", np.ones((3, 3)), widths, heights)
    before = source.read_bytes()
    output = tmp_path / "out.gds"
    report = converter.png2gds(source, output)
    layout, region = read_gds(output)
    assert layout.dbu == pytest.approx(0.001)
    assert (region ^ db.Region(db.Box(0, 0, *size))).is_empty()
    assert report["Dynamic boundaries assigned 50 nm"] == side
    assert report["Solid cells"] == 9
    assert report["Effective grid"] == "3 x 3 cells"
    assert source.read_bytes() == before
    motif, stored_widths, stored_heights, _, _ = converter.read_png(source)
    np.testing.assert_array_equal(motif, np.ones((3, 3), dtype=bool))
    assert stored_widths == widths and stored_heights == heights


def test_generated_png_keeps_full_motif_and_converts_with_halo(tmp_path):
    from wfc.cli import main

    motif = np.array([[1, 1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 1]], dtype=bool)
    source = write_png(tmp_path / "source.png", motif, [0, 3, 5, 0], [0, 7, 11, 0])
    directory = tmp_path / "generated"
    assert main([
        "generate", "--sample", str(source), "--rule", "squish-wildcard",
        "--patch-size", "4", "--output-size", "1", "1", "--seed", "0",
        "--max-attempts", "1", "--output-dir", str(directory),
    ]) == 0
    generated = next(directory.rglob("image_seed0.png"))
    with Image.open(generated) as image:
        assert image.mode == "1"
        np.testing.assert_array_equal(np.asarray(image), motif)
        metadata = json.loads(image.text["wfc_geometry"])
    assert metadata["widths"] == [0, 3, 5, 0]
    assert metadata["heights"] == [0, 7, 11, 0]
    before = generated.read_bytes()
    output = tmp_path / "generated.gds"
    report = converter.png2gds(generated, output)
    layout, region = read_gds(output)
    assert layout.dbu == pytest.approx(0.001)
    # Full 108 x 118 nm motif, including four 50 nm borders, with two holes.
    expected = (db.Region(db.Box(0, 0, 108, 118)) - db.Region(db.Box(53, 61, 58, 68))
                - db.Region(db.Box(50, 50, 53, 61)))
    assert (region ^ expected).is_empty()
    assert report["Solid cells"] == 14
    assert report["Dynamic boundaries assigned 50 nm"] == "top, bottom, left, right"
    assert report["Dimension totals"] == "108 x 118 nm"
    assert generated.read_bytes() == before


def test_positive_empty_margins_retain_physical_size(tmp_path):
    source = write_png(tmp_path / "source.png", [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                       [3.0, 5.0, 7.0], [11.0, 13.0, 17.0])
    output = tmp_path / "out.gds"
    converter.png2gds(source, output)
    layout, region = read_gds(output)
    assert layout.dbu == pytest.approx(0.001)
    assert region.bbox() == db.Box(3, 17, 8, 30)


def test_holes_internal_zero_rows_paths_and_negative_hierarchy(tmp_path):
    layout = db.Layout()
    layout.dbu = 0.001
    top, child = layout.create_cell("TOP"), layout.create_cell("CHILD")
    index = layout.layer(4, 9)
    ring = db.Region(db.Box(0, 0, 11, 9)) - db.Region(db.Box(2, 3, 8, 7))
    child.shapes(index).insert(ring)
    child.shapes(index).insert(db.Path([db.Point(0, 15), db.Point(11, 15)], 2))
    top.insert(db.CellInstArray(child.cell_index(), db.Trans(db.Trans.R180, -30, -50)))
    top.shapes(layout.layer(99, 0)).insert(db.Text("labels are not geometry", db.Trans()))
    source, png, output = tmp_path / "source.gds", tmp_path / "out.png", tmp_path / "out.gds"
    layout.write(str(source))
    converter.gds2png(source, png)
    motif, _ = assert_padded_png(png)
    assert (~motif[1:-1, 1:-1].any(axis=1)).any()  # Internal gap must not be cropped.
    converter.png2gds(png, output)
    original_layout, original = read_gds(source, layer=(4, 9))
    restored_layout, restored = read_gds(output)
    assert (normalized(original, original_layout.dbu) ^ normalized(restored, restored_layout.dbu)).is_empty()


def test_one_dbu_cells_and_corner_touching_shapes(tmp_path):
    layout = db.Layout()
    top = layout.create_cell("TOP")
    layer = layout.layer(0, 0)
    top.shapes(layer).insert(db.Box(0, 0, 1, 1))
    top.shapes(layer).insert(db.Box(1, 1, 2, 2))
    source, output = tmp_path / "corners.gds", tmp_path / "corners.png"
    layout.write(str(source))
    converter.gds2png(source, output)
    motif, _ = assert_padded_png(output)
    np.testing.assert_array_equal(motif[1:-1, 1:-1], [[0, 1], [1, 0]])


@pytest.mark.parametrize("size,shift,rotation,accepted", [(1, 0, 0, False), (2, 0, 0, True),
                                                        (2, 1, 0, False), (2, 0, 45, False)])
def test_instance_scaling_must_not_round_geometry(tmp_path, size, shift, rotation, accepted):
    layout = db.Layout()
    top, middle, child = [layout.create_cell(name) for name in ("TOP", "MIDDLE", "CHILD")]
    child.shapes(layout.layer(0, 0)).insert(db.Box(0, 0, size, size))
    middle.insert(db.CellInstArray(child.cell_index(), db.Trans(shift, shift)))
    top.insert(db.CellInstArray(middle.cell_index(), db.ICplxTrans(0.5, rotation, False, 0, 0)))
    source, output = tmp_path / "scaled.gds", tmp_path / "out.png"
    layout.write(str(source))
    if accepted:
        converter.gds2png(source, output)
        motif, metadata = assert_padded_png(output)
        assert motif.shape == (3, 3)
        assert metadata["widths"] == metadata["heights"] == [0, 1, 0]
    else:
        with pytest.raises(ValueError, match="off the input DBU grid|rectilinear"):
            converter.gds2png(source, output)
        assert not output.exists()


def test_explicit_cell_and_layer_selection(tmp_path):
    layout = db.Layout()
    first, second = layout.create_cell("FIRST"), layout.create_cell("SECOND")
    for pair in [(1, 0), (2, 3)]:
        first.shapes(layout.layer(*pair)).insert(db.Box(0, 0, 7, 11))
    second.shapes(layout.layer(8, 0)).insert(db.Box(0, 0, 3, 5))
    source, output = tmp_path / "multiple.gds", tmp_path / "out.png"
    layout.write(str(source))
    with pytest.raises(ValueError, match="specify --cell"):
        converter.gds2png(source, output)
    with pytest.raises(ValueError, match="specify --layer"):
        converter.gds2png(source, output, cell_name="FIRST")
    with pytest.raises(ValueError, match="cell not found"):
        converter.gds2png(source, output, cell_name="UNKNOWN")
    with pytest.raises(ValueError, match="no solid geometry"):
        converter.gds2png(source, output, cell_name="FIRST", layer=(9, 9))
    report = converter.gds2png(source, output, cell_name="FIRST", layer=(2, 3))
    assert report["Layer/datatype"] == "2/3"


@pytest.mark.parametrize("changes,error", [
    ({"schema": "range-pattern-wfc.geometry"}, "schema"),
    ({"version": 2}, "version"),
    ({"version": True}, "version"),
    ({"unit": "um"}, "unit"),
    ({"origin": "bottom-left"}, "origin"),
    ({"widths": [1]}, "length"),
    ({"widths": [1, 0, 1]}, "only outer"),
    ({"widths": [-1, 1, 1]}, "positive"),
    ({"heights": [1, float("nan"), 1]}, "finite"),
    ({"heights": [1, float("inf"), 1]}, "finite"),
    ({"widths": [True, 1, 1]}, "finite"),
    ({"widths": ["1", 1, 1]}, "finite"),
])
def test_invalid_metadata_and_dynamic_boundaries(tmp_path, changes, error):
    values = dict(widths=[1, 1, 1], heights=[1, 1, 1])
    values.update(changes)
    source = write_png(tmp_path / "invalid.png", np.ones((3, 3)), **values)
    output = tmp_path / "out.gds"
    with pytest.raises(ValueError, match=error):
        converter.png2gds(source, output)
    assert not output.exists()


@pytest.mark.parametrize("mode,value,error", [("L", 127, "binary"), ("RGB", (255, 255, 255), "grayscale"), ("1", 1, "missing")])
def test_invalid_pixel_formats_or_missing_metadata(tmp_path, mode, value, error):
    source = tmp_path / "invalid.png"
    Image.new(mode, (3, 3), value).save(source)
    with pytest.raises(ValueError, match=error):
        converter.png2gds(source, tmp_path / "out.gds")


def test_binary_8bit_input_is_supported(tmp_path):
    source = write_png(tmp_path / "source.png", [[1, 0], [0, 1]], [1, 1], [1, 1])
    with Image.open(source) as image:
        info = PngImagePlugin.PngInfo()
        info.add_itxt("wfc_geometry", image.text["wfc_geometry"])
        converted = image.convert("L")
    converted.save(source, pnginfo=info)
    converter.png2gds(source, tmp_path / "out.gds")


def test_dynamic_border_only_motif_is_preserved(tmp_path):
    source = write_png(tmp_path / "border.png", [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
                       [0, 1, 0], [0, 1, 0])
    output = tmp_path / "border.gds"
    converter.png2gds(source, output)
    layout, region = read_gds(output)
    assert layout.dbu == pytest.approx(0.001)
    expected = db.Region(db.Box(0, 0, 101, 101)) - db.Region(db.Box(50, 50, 51, 51))
    assert (region ^ expected).is_empty()


def test_single_dynamic_cell_uses_one_halo_per_axis(tmp_path):
    source = write_png(tmp_path / "single.png", [[1]], [0], [0])
    output = tmp_path / "single.gds"
    report = converter.png2gds(source, output)
    layout, region = read_gds(output)
    assert layout.dbu == pytest.approx(0.05)  # One DBU is 50 nm.
    assert (region ^ db.Region(db.Box(0, 0, 1, 1))).is_empty()
    assert report["Dimension totals"] == "50 x 50 nm"


def test_empty_geometries_and_diagonal_edges_are_rejected(tmp_path):
    source = write_png(tmp_path / "empty.png", np.zeros((3, 3)), [0, 1, 0], [0, 1, 0])
    with pytest.raises(ValueError, match="no solid geometry"):
        converter.png2gds(source, tmp_path / "out.gds")
    for name, polygon in [("empty", None), ("diagonal", db.Polygon([db.Point(0, 0), db.Point(4, 0), db.Point(2, 4)]))]:
        layout = db.Layout()
        cell = layout.create_cell("TOP")
        if polygon is not None:
            cell.shapes(layout.layer(0, 0)).insert(polygon)
        path = tmp_path / (name + ".gds")
        layout.write(str(path))
        with pytest.raises(ValueError, match="no solid geometry|rectilinear"):
            converter.gds2png(path, tmp_path / (name + ".png"))


def test_exact_decimal_gcd_and_coordinate_overflow(tmp_path):
    source = write_png(tmp_path / "overflow.png", [[1, 1]], [1.0, 0.0000000001], [1.0])
    with pytest.raises(ValueError, match="32-bit"):
        converter.png2gds(source, tmp_path / "out.gds")
    # Decimal lexemes must not round through float64 before computing the GCD.
    info = PngImagePlugin.PngInfo()
    info.add_itxt("wfc_geometry", '{"schema":"squish-geometry","version":1,"unit":"nm",'
                  '"origin":"top-left","widths":[0.1234567890123456789],"heights":[0.1234567890123456789]}')
    path = tmp_path / "precise.png"
    Image.new("1", (1, 1), 1).save(path, pnginfo=info)
    _, widths, heights, _, _ = converter.read_png(path)
    assert widths == heights == [Fraction("0.1234567890123456789")]
    assert "0.1234567890123456789" in converter._metadata_json(widths, heights)
    with pytest.raises(ValueError, match="DBU loses decimal precision"):
        converter.integer_grid(widths, heights)


def test_atomic_overwrite_and_validation_preserve_existing_output(tmp_path):
    source = write_png(tmp_path / "source.png", [[1]], [1], [1])
    output = tmp_path / "out.gds"
    output.write_bytes(b"existing data")
    with pytest.raises(FileExistsError, match="--force"):
        converter.png2gds(source, output)
    assert output.read_bytes() == b"existing data"
    converter.png2gds(source, output, overwrite=True)
    before = output.read_bytes()
    write_png(source, [[0]], [1], [1])
    with pytest.raises(ValueError, match="no solid geometry"):
        converter.png2gds(source, output, overwrite=True)
    assert output.read_bytes() == before
    assert not list(tmp_path.glob(".squish-convert-*"))
