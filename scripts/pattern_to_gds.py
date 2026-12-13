"""Export squish NPZ geometry to GDS/OAS using the optional Proteus package."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wfc import load_squish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        from proteus import layer, mlo
    except ImportError:
        parser.error("GDS/OAS export requires the Proteus package")

    outputs, covers = [], []
    offset = 0.0
    for path in args.inputs:
        sample = load_squish(path)
        # Squish input uses top-left coordinates; GDS explicitly uses bottom-left.
        rectangles = [
            mlo.createRectangle([x0, y0], [x1, y1])
            for x0, y0, x1, y1 in sample.to_bbox_list(origin="bottom-left")
        ]
        if rectangles:
            polygons = mlo.move(layer.sum(rectangles), offset=[offset, 0.0])
            outputs.append(polygons)
            covers.append(mlo.layerBoundingBox(polygons))
        offset += float(sample.widths.sum()) + 100.0
    if not outputs:
        parser.error("input motifs contain no filled cells")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    layer.writeGds({(0, 0): layer.sum(outputs), (300, 0): layer.sum(covers)}, str(args.output))


if __name__ == "__main__":
    main()
