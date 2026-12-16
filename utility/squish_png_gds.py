#!/usr/bin/env python3
r"""Convert squish-geometry PNGs and rectilinear GDS layouts using KLayout.

Install into your Python environment:
    python -m pip install numpy Pillow klayout

Examples (from the repository root):
    python scripts/squish_png_gds.py png2gds \
        samples/squish_patterns/layout_002.png --output layout_002.gds
    python scripts/squish_png_gds.py gds2png \
        layout_002.gds --output layout_002_roundtrip.png
    python scripts/squish_png_gds.py print-info \
        samples/squish_patterns/layout_002.png

Use --layer 0/0 and --cell TOP to select a layer/datatype and cell explicitly.
Existing output files require --force. This script does not import wfc.
print-info displays image properties and metadata without converting the image.

PNG pixels: black = empty (0), white = solid (1), origin at the top-left.
The wfc_geometry iTXt JSON uses schema squish-geometry, version 1, unit nm,
origin top-left, widths (one per column), and heights (one per row).
Zero dimensions mean dynamic/unspecified, not a physical zero-sized cell.
They are permitted only at the outermost rows/columns, which must be empty.
png2gds omits these boundaries; positive-sized empty margins retain their size.
gds2png crops to the geometry bounding box, normalizes its lower-left to (0,0),
and adds one empty pixel on every side with zero dimension metadata.
Holes and internal gaps remain intact. Absolute placement, hierarchy, labels,
and redundant source-grid subdivisions are not preserved in the PNG.
Instance transforms must keep polygon vertices on the input DBU grid;
off-grid scaling is rejected rather than silently rounded by KLayout.
"""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import reduce
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import tempfile

import klayout.db as db
import numpy as np
from PIL import Image, PngImagePlugin


SCHEMA = "squish-geometry"
METADATA_KEY = "wfc_geometry"
GDS_MAX_COORD = 2**31 - 1


def decimal_text(value):
    """Serialize finite decimal fractions without float conversion or rounding."""
    value = Fraction(value)
    with localcontext() as context:
        context.prec = max(28, len(str(abs(value.numerator))) + value.denominator.bit_length() + 2)
        text = format(Decimal(value.numerator) / Decimal(value.denominator), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _dimensions(metadata, name, length):
    values = metadata.get(name)
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"{name} must be an array of length {length}")
    result = []
    for index, value in enumerate(values):
        if (
            isinstance(value, bool) or not isinstance(value, (int, Decimal))
            or (isinstance(value, Decimal) and not value.is_finite())
        ):
            raise ValueError(f"{name}[{index}] must be a finite number")
        value = Fraction(value)
        if value < 0 or (value == 0 and index not in (0, length - 1)):
            raise ValueError(f"{name}[{index}] must be positive; only outer dimensions may be zero")
        result.append(value)
    return result


def read_png(source):
    """Read exact decimal dimensions and remove only unspecified empty boundaries."""
    with Image.open(source) as image:
        if image.format != "PNG" or image.mode not in ("1", "L"):
            raise ValueError("input must be a 1-bit or binary 8-bit grayscale PNG")
        pixels = np.asarray(image)
        if image.mode == "L" and not np.all((pixels == 0) | (pixels == 255)):
            raise ValueError("8-bit PNG pixels must be binary (0 or 255)")
        motif = pixels.astype(bool)
        raw = image.text.get(METADATA_KEY)
        if raw is None:
            raise ValueError(f"PNG is missing {METADATA_KEY} metadata")
        metadata = json.loads(raw, parse_float=Decimal, parse_constant=Decimal)
    if not isinstance(metadata, dict) or metadata.get("schema") != SCHEMA:
        raise ValueError(f"PNG schema must be {SCHEMA}")
    if type(metadata.get("version")) is not int or metadata["version"] != 1:
        raise ValueError("unsupported PNG metadata version; expected 1")
    if metadata.get("unit") != "nm" or metadata.get("origin") != "top-left":
        raise ValueError("PNG metadata must specify unit=nm and origin=top-left")

    heights = _dimensions(metadata, "heights", motif.shape[0])
    widths = _dimensions(metadata, "widths", motif.shape[1])
    for index, value in enumerate(heights):
        if value == 0 and motif[index, :].any():
            raise ValueError("dynamic height requires an entirely empty motif row")
    for index, value in enumerate(widths):
        if value == 0 and motif[:, index].any():
            raise ValueError("dynamic width requires an entirely empty motif column")
    borders = dict(top=heights[0] == 0, bottom=heights[-1] == 0,
                   left=widths[0] == 0, right=widths[-1] == 0)
    rows = slice(int(borders["top"]), len(heights) - int(borders["bottom"]))
    cols = slice(int(borders["left"]), len(widths) - int(borders["right"]))
    original_shape = motif.shape
    motif, widths, heights = motif[rows, cols], widths[cols], heights[rows]
    if motif.size == 0 or not motif.any():
        raise ValueError("PNG contains no solid geometry after removing dynamic boundaries")
    return motif, widths, heights, original_shape, borders


def integer_grid(widths, heights):
    """Find the largest exact dimension GCD in nm, then form integer coordinates."""
    values = widths + heights
    scale = reduce(math.lcm, (value.denominator for value in values))
    divisor = reduce(math.gcd, (value.numerator * (scale // value.denominator) for value in values))
    dbu_nm = Fraction(divisor, scale)
    dbu_um = float(dbu_nm / 1000)
    if not math.isfinite(dbu_um) or dbu_um <= 0:
        raise ValueError("calculated DBU cannot be represented by KLayout")
    if Fraction(str(dbu_um)) * 1000 != dbu_nm:
        raise ValueError("calculated DBU loses decimal precision in KLayout; dimensions are not quantized")
    xs = [0, *accumulate(int(value / dbu_nm) for value in widths)]
    ys = [0, *accumulate(int(value / dbu_nm) for value in heights)]
    if max(xs[-1], ys[-1]) > GDS_MAX_COORD:
        raise ValueError("exact dimension GCD would exceed GDS signed 32-bit coordinate range")
    return xs, ys, dbu_nm


def _write_output(source, output, suffix, overwrite, writer):
    """Finish writing before atomically publishing; never truncate an existing file."""
    source, output = Path(source), Path(output)
    if output.suffix.lower() != suffix:
        raise ValueError(f"output must have a {suffix} extension")
    if source.resolve() == output.resolve():
        raise ValueError("output must not replace the input")
    if output.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output}; use --force to overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".squish-convert-", dir=output.parent) as directory:
        temporary = Path(directory) / ("output" + suffix)
        writer(temporary)
        if overwrite:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)


def _extent(widths, heights):
    return f"{decimal_text(sum(widths))} x {decimal_text(sum(heights))} nm"


def _bbox_text(box, dbu_nm):
    coords = (box.left, box.bottom, box.right, box.top)
    return "(" + ", ".join(decimal_text(value * dbu_nm) for value in coords) + ") nm"


def _dbu_text(dbu_nm):
    return f"{decimal_text(dbu_nm)} nm ({decimal_text(dbu_nm / 1000)} um)"


def png2gds(source, output, *, layer=(0, 0), cell_name="TOP", overwrite=False):
    motif, widths, heights, original_shape, borders = read_png(source)
    xs, ys, dbu_nm = integer_grid(widths, heights)
    layout = db.Layout()
    layout.dbu = float(dbu_nm / 1000)
    cell = layout.create_cell(cell_name)
    region = db.Region()
    for row, col in zip(*np.where(motif)):
        region.insert(db.Box(xs[col], ys[-1] - ys[row + 1], xs[col + 1], ys[-1] - ys[row]))
    region.merge()
    cell.shapes(layout.layer(*layer)).insert(region)
    _write_output(source, output, ".gds", overwrite, lambda path: layout.write(str(path)))
    return {
        "Direction": "png2gds", "Input": str(source), "Output": str(output),
        "Schema": f"{SCHEMA} v1", "Cell": cell.name, "Layer/datatype": f"{layer[0]}/{layer[1]}",
        "DBU": _dbu_text(dbu_nm),
        "PNG size": f"{original_shape[1]} x {original_shape[0]} pixels (width x height)",
        "Effective grid": f"{motif.shape[1]} x {motif.shape[0]} cells",
        "Dynamic boundaries omitted": ", ".join(side for side, present in borders.items() if present) or "none",
        "Dimension totals": _extent(widths, heights),
        "Solid cells": int(motif.sum()), "Merged polygons": region.size(),
        "Geometry bbox (xmin, ymin, xmax, ymax)": _bbox_text(region.bbox(), dbu_nm),
    }


def _select_cell(layout, name):
    if name is not None:
        cell = layout.cell(name)
        if cell is None:
            raise ValueError(f"cell not found: {name}")
        return cell
    cells = list(layout.top_cells())
    if len(cells) != 1:
        names = ", ".join(cell.name for cell in cells) or "none"
        raise ValueError(f"expected one top cell; specify --cell (available: {names})")
    return cells[0]


def _select_region(layout, cell, layer):
    candidates = []
    for index in layout.layer_indices():
        info = layout.get_info(index)
        pair = (info.layer, info.datatype)
        if layer is not None and pair != layer:
            continue
        region = _exact_region(cell, index)
        if not region.is_empty():
            candidates.append((pair, region))
    if not candidates:
        raise ValueError("selected cell/layer contains no solid geometry")
    if len(candidates) != 1:
        names = ", ".join(f"{pair[0]}/{pair[1]}" for pair, _ in candidates)
        raise ValueError(f"multiple geometry layers; specify --layer (available: {names})")
    return candidates[0]


def _exact_region(cell, index):
    """Reject instance transforms that KLayout's integer Region would round."""
    iterator = cell.begin_shapes_rec(index)
    while not iterator.at_end():
        shape = iterator.shape()
        if shape.is_box() or shape.is_polygon() or shape.is_path():
            # ICplxTrans.disp exposes a rounded integer vector even when the
            # composed transform internally contains a fractional displacement.
            transform = db.DCplxTrans(iterator.trans())
            turns = transform.angle / 90
            if not turns.is_integer():
                raise ValueError("GDS geometry must be rectilinear; instance rotation is not a multiple of 90 degrees")
            scale = Fraction(str(transform.mag))
            dx, dy = Fraction(str(transform.disp.x)), Fraction(str(transform.disp.y))
            if scale.denominator != 1 or dx.denominator != 1 or dy.denominator != 1:
                polygon = shape.polygon
                points = list(polygon.each_point_hull())
                for hole in range(polygon.holes()):
                    points.extend(polygon.each_point_hole(hole))
                for point in points:
                    x, y = point.x * scale, point.y * scale
                    if transform.is_mirror():
                        y = -y
                    for _ in range(int(turns) % 4):
                        x, y = -y, x
                    if (x + dx).denominator != 1 or (y + dy).denominator != 1:
                        raise ValueError("instance transform places vertices off the input DBU grid; rounding is not allowed")
        iterator.next()
    return db.Region(cell.begin_shapes_rec(index)).merged()


def region_grid(region, dbu_nm):
    """Scan merged boundaries on an exact nonuniform grid, retaining holes/gaps."""
    if not region.non_rectilinear().is_empty():
        raise ValueError("GDS geometry must be rectilinear; diagonal edges are not supported")
    edges = [(edge.p1.x, edge.p1.y, edge.p2.x, edge.p2.y) for edge in region.edges().each()]
    xs = sorted({x for x1, _, x2, _ in edges for x in (x1, x2)})
    ys = sorted({y for _, y1, _, y2 in edges for y in (y1, y2)})
    if len(xs) < 2 or len(ys) < 2:
        raise ValueError("GDS contains no positive-area geometry")
    x_indices = {x: index for index, x in enumerate(xs)}
    vertical = [(x1, min(y1, y2), max(y1, y2)) for x1, y1, x2, y2 in edges if x1 == x2]
    motif = np.zeros((len(ys) - 1, len(xs) - 1), dtype=bool)
    for row, (bottom, top) in enumerate(zip(ys, ys[1:])):
        # Doubled integer midpoints avoid rounding a one-DBU cell onto its edge.
        middle = bottom + top
        crossings = sorted(x for x, low, high in vertical if 2 * low < middle < 2 * high)
        if len(crossings) % 2:
            raise ValueError("invalid polygon boundaries: odd scanline crossing count")
        for left, right in zip(crossings[::2], crossings[1::2]):
            motif[-1 - row, x_indices[left]:x_indices[right]] = True
    widths = [(right - left) * dbu_nm for left, right in zip(xs, xs[1:])]
    heights = [(top - bottom) * dbu_nm for bottom, top in zip(ys, ys[1:])][::-1]
    return motif, widths, heights


def _metadata_json(widths, heights):
    # Keep dimensions as exact JSON numbers, even when float64 would round them.
    fields = json.dumps({"schema": SCHEMA, "version": 1, "origin": "top-left", "unit": "nm"})[:-1]
    for name, values in (("widths", widths), ("heights", heights)):
        fields += f', "{name}": [' + ",".join(decimal_text(value) for value in values) + "]"
    return fields + "}"


def gds2png(source, output, *, layer=None, cell_name=None, overwrite=False):
    layout = db.Layout()
    layout.read(str(source))
    if not math.isfinite(layout.dbu) or layout.dbu <= 0:
        raise ValueError("input GDS DBU must be finite and positive")
    dbu_nm = Fraction(str(layout.dbu)) * 1000
    cell = _select_cell(layout, cell_name)
    layer, region = _select_region(layout, cell, layer)
    box = region.bbox()
    motif, widths, heights = region_grid(region, dbu_nm)
    padded = np.pad(motif, 1, constant_values=False)
    info = PngImagePlugin.PngInfo()
    info.add_itxt(METADATA_KEY, _metadata_json([0, *widths, 0], [0, *heights, 0]), zip=False)
    image = Image.fromarray(padded)
    _write_output(source, output, ".png", overwrite,
                  lambda path: image.save(path, format="PNG", pnginfo=info))
    return {
        "Direction": "gds2png", "Input": str(source), "Output": str(output),
        "Schema": f"{SCHEMA} v1", "Cell": cell.name, "Layer/datatype": f"{layer[0]}/{layer[1]}",
        "Input DBU": _dbu_text(dbu_nm),
        "PNG size": f"{padded.shape[1]} x {padded.shape[0]} pixels (width x height)",
        "Effective grid": f"{motif.shape[1]} x {motif.shape[0]} cells",
        "Dynamic border added": "1 pixel on all sides; motif=0, widths/heights endpoints=0 (unspecified)",
        "Dimension totals": _extent(widths, heights),
        "Solid cells": int(motif.sum()), "Merged polygons": region.size(),
        "Source bbox (xmin, ymin, xmax, ymax)": _bbox_text(box, dbu_nm),
        "Translation to origin": f"({decimal_text(-box.left * dbu_nm)}, {decimal_text(-box.bottom * dbu_nm)}) nm",
        "Normalized geometry bbox": _bbox_text(db.Box(0, 0, box.width(), box.height()), dbu_nm),
    }


def _layer_argument(value):
    try:
        parts = value.split("/")
        if len(parts) != 2:
            raise ValueError
        layer, datatype = (int(part) for part in parts)
        if not (0 <= layer <= 65535 and 0 <= datatype <= 65535):
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("layer must be L/D, with both numbers in 0..65535") from None
    return layer, datatype


def print_info(source):
    """Inspect a PNG, preserving text metadata exactly as stored, including numbers."""
    with Image.open(source) as image:
        if image.format != "PNG":
            raise ValueError("print-info requires a PNG image")
        image.load()  # Include metadata chunks following the image data.
        report = {
            "Input": str(source), "Format": image.format,
            "PNG size": f"{image.width} x {image.height} pixels (width x height)",
            "Pixel mode": image.mode,
        }
        if not image.info:
            report["Metadata"] = "none"
        for key, value in image.info.items():
            report[f"Metadata [{key}]"] = f"<{len(value)} bytes>" if isinstance(value, bytes) else value
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("png2gds", "gds2png"):
        subparser = commands.add_parser(command)
        subparser.add_argument("input", type=Path)
        subparser.add_argument("-o", "--output", type=Path, required=True)
        subparser.add_argument("--layer", type=_layer_argument, metavar="L/D", help="Layer/datatype (PNG to GDS default: 0/0)")
        subparser.add_argument("--cell", help="Cell name (PNG to GDS default: TOP)")
        subparser.add_argument("--force", action="store_true", help="Overwrite existing output")
    info_parser = commands.add_parser("print-info", help="Print PNG properties and metadata")
    info_parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "print-info":
            report = print_info(args.input)
        elif args.command == "png2gds":
            report = png2gds(args.input, args.output, layer=args.layer or (0, 0),
                             cell_name=args.cell or "TOP", overwrite=args.force)
        else:
            report = gds2png(args.input, args.output, layer=args.layer,
                             cell_name=args.cell, overwrite=args.force)
    except (OSError, ValueError, RuntimeError, OverflowError, MemoryError) as exc:
        parser.error(str(exc))
    for name, value in report.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
