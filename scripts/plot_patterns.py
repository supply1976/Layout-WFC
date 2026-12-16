"""Preview Squish PNGs: known physical geometry and the complete binary motif."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wfc import load_squish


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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for i, path in enumerate(args.inputs):
            sample = load_squish(path)
            known_y, known_x = sample.heights > 0, sample.widths > 0
            fig, axes = plt.subplots(1, 2, figsize=(8, 5))
            figures.append(fig)
            if known_y.any() and known_x.any():
                xs = np.r_[0, np.cumsum(sample.widths[known_x])]
                ys = np.r_[0, np.cumsum(sample.heights[known_y])]
                axes[0].pcolormesh(xs, ys, sample.motif[np.ix_(known_y, known_x)], cmap="gray", vmin=0, vmax=1)
                axes[0].invert_yaxis()
            axes[0].set(xlabel="width (nm)", ylabel="height (nm)", title="Known geometry")
            axes[1].imshow(sample.motif, cmap="gray", vmin=0, vmax=1)
            axes[1].set_title("Full motif, including dynamic border")
            for ax in axes:
                ax.set_aspect("equal")
            fig.tight_layout()
            fig.savefig(args.output_dir / f"preview_{i}_{path.stem}.png", dpi=150)
            if not args.show_plots:
                plt.close(fig)
                figures.pop()
        if args.show_plots:
            plt.show()
    finally:
        for figure in figures:
            plt.close(figure)


if __name__ == "__main__":
    main()
