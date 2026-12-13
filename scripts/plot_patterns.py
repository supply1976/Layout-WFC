"""Plot squish NPZ samples or generated outputs, with a top-left origin."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wfc import RangeOutputAdapter, load_squish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--show-plots", action="store_true")
    args = parser.parse_args()
    import matplotlib
    if not args.show_plots:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = []
    try:
        for i, path in enumerate(args.inputs):
            sample = load_squish(path)
            figure = RangeOutputAdapter().render(sample, i, args.output_dir, args.show_plots)
            if figure is not None:
                figures.append(figure)
        if args.show_plots:
            plt.show()
    finally:
        for figure in figures:
            plt.close(figure)


if __name__ == "__main__":
    main()
