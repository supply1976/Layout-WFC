"""Pixel reconstruction and range-pattern geometry/plotting."""

from pathlib import Path

import numpy as np
from PIL import Image


def _grid(grid, count):
    grid = np.asarray(grid)
    if (
        grid.ndim != 2 or 0 in grid.shape or grid.dtype.kind not in "iu"
        or np.any(grid < 0) or np.any(grid >= count)
    ):
        raise ValueError("grid must be a nonempty integer matrix of valid token IDs")
    return grid


def _stitch(patterns, grid, stride):
    ny, nx, channels = patterns.shape[1:]
    sy, sx = stride
    shape = (ny + (grid.shape[0] - 1) * sy, nx + (grid.shape[1] - 1) * sx)
    output = np.zeros((*shape, channels), dtype=patterns.dtype)
    occupied = np.zeros(shape, dtype=bool)
    for y, row in enumerate(grid):
        for x, token in enumerate(row):
            ys, xs = slice(y * sy, y * sy + ny), slice(x * sx, x * sx + nx)
            patch = patterns[token]
            existing = output[ys, xs]
            mask = occupied[ys, xs]
            if not np.array_equal(existing[mask], patch[mask]):
                raise ValueError("cannot reconstruct patches with conflicting overlaps")
            existing[:] = patch
            occupied[ys, xs] = True
    return output


class PNGRenderer:
    def __init__(self, library):
        if library.mode != "png":
            raise ValueError("PNGRenderer requires a PNG pattern library")
        self.library = library

    def grid_to_array(self, grid):
        return _stitch(self.library.patterns, _grid(grid, self.library.K), self.library.stride)

    def render(self, grid):
        pixels = self.grid_to_array(grid)
        return Image.fromarray(pixels[..., 0] if pixels.shape[-1] == 1 else pixels)


class RangePatternRenderer:
    """Reconstruct encoded patterns and decode physical dimensions in nanometers."""

    def __init__(self, patterns, index_to_width, index_to_height, context_size=50):
        self.patterns = np.asarray(patterns)
        if (
            self.patterns.ndim != 4 or self.patterns.shape[-1] != 3
            or min(self.patterns.shape[1:3]) < 3 or len(self.patterns) == 0
            or self.patterns.dtype.kind not in "iu" or np.any(self.patterns < 0)
        ):
            raise ValueError("range renderer requires (K, Ny>=3, Nx>=3, 3) patterns")
        if not np.isfinite(context_size) or context_size <= 0:
            raise ValueError("context_size must be finite and positive")
        self.index_to_width = dict(index_to_width)
        self.index_to_height = dict(index_to_height)
        self.index_to_width[0] = context_size
        self.index_to_height[0] = context_size

    def pattern_decode(self, pattern, remove_context=False):
        pattern = np.asarray(pattern)
        if (
            pattern.ndim != 3 or pattern.shape[-1] != 3
            or min(pattern.shape[:2]) < 3 or pattern.dtype.kind not in "iu"
        ):
            raise ValueError("encoded pattern must have shape (Ny>=3, Nx>=3, 3) with integer values")
        motif, h, w = pattern[..., 0], pattern[..., 1], pattern[..., 2]
        if (
            not np.all((motif == 0) | (motif == 1))
            or not np.all(h == h[:, :1]) or not np.all(w == w[:1, :])
        ):
            raise ValueError("invalid motif or inconsistent encoded row/column dimensions")
        if (
            np.any(h[[0, -1]]) or np.any(w[:, [0, -1]])
            or np.any(h[1:-1] <= 0) or np.any(w[:, 1:-1] <= 0)
        ):
            raise ValueError("dimension IDs must be positive inside, with zero context boundaries")
        try:
            heights = np.array([self.index_to_height[i] for i in h[:, 0]], dtype=float)
            widths = np.array([self.index_to_width[i] for i in w[0]], dtype=float)
        except KeyError as exc:
            raise ValueError(f"missing dimension ID {exc.args[0]}") from exc
        if (
            not np.all(np.isfinite(heights)) or not np.all(np.isfinite(widths))
            or np.any(heights <= 0) or np.any(widths <= 0)
        ):
            raise ValueError("decoded dimensions must be finite and positive")
        if remove_context:
            return motif[1:-1, 1:-1], heights[1:-1], widths[1:-1]
        return motif, heights, widths

    def grid_to_encoded_pattern(self, grid):
        grid = _grid(grid, len(self.patterns))
        ny, nx = self.patterns.shape[1:3]
        motif = _stitch(self.patterns[..., :1], grid, (1, 1))[..., 0]
        widths = np.concatenate([
            self.patterns[grid[0, 0], 1, 1:-1, 2],
            self.patterns[grid[0, 1:], 1, -2, 2],
        ])
        heights = np.concatenate([
            self.patterns[grid[0, 0], 1:-1, 1, 1],
            self.patterns[grid[1:, 0], -2, 1, 1],
        ])
        enc_h, enc_w = np.meshgrid(np.pad(heights, 1), np.pad(widths, 1), indexing="ij")
        output = np.stack((motif, enc_h, enc_w), axis=-1)
        for y, row in enumerate(grid):
            for x, token in enumerate(row):
                if not np.array_equal(
                    output[y + 1:y + ny - 1, x + 1:x + nx - 1, 1:],
                    self.patterns[token, 1:-1, 1:-1, 1:],
                ):
                    raise ValueError("cannot reconstruct conflicting range dimensions")
        return output

    def pattern_to_bbox_list(self, pattern):
        """Return [llx, lly, urx, ury] boxes, with origin at the lower left."""
        motif, heights, widths = self.pattern_decode(pattern, remove_context=True)
        motif, heights = np.flipud(motif), heights[::-1]
        ys = np.concatenate(([0], np.cumsum(heights)))
        xs = np.concatenate(([0], np.cumsum(widths)))
        return [
            [float(xs[x]), float(ys[y]), float(xs[x + 1]), float(ys[y + 1])]
            for y, x in zip(*np.where(motif == 1))
        ]

    @staticmethod
    def _display(motif):
        display = motif.astype(float).copy()
        border = np.zeros(motif.shape, dtype=bool)
        border[[0, -1]] = True
        border[:, [0, -1]] = True
        display[border] = 0.3 + 0.4 * display[border]
        return display

    def plot_output_pattern(self, pattern, seed, savedir=None):
        import matplotlib.pyplot as plt

        motif, heights, widths = self.pattern_decode(pattern)
        ys = np.concatenate(([0], np.cumsum(heights)))
        xs = np.concatenate(([0], np.cumsum(widths)))
        display = self._display(motif)
        fig, axes = plt.subplots(1, 2, figsize=(8, 6))
        axes[0].pcolormesh(xs, ys, display, cmap="gray", vmin=0, vmax=1)
        axes[0].set(xlabel="width (nm)", ylabel="height (nm)", title=f"WFC output, seed={seed}")
        axes[0].set_xticks([xs[1], xs[-2]], ["0", f"{xs[-2] - xs[1]:.1f}"])
        axes[0].set_yticks([ys[1], ys[-2]], ["0", f"{ys[-2] - ys[1]:.1f}"])
        axes[1].pcolormesh(display, cmap="gray", vmin=0, vmax=1, edgecolors="blue", linewidth=0.5)
        axes[1].axis("off")
        axes[1].set_title(
            f"motif {motif.shape}\nw={widths[1:-1].tolist()}"
            f"\nh={heights[1:-1].tolist()}", fontsize=8,
        )
        for ax in axes:
            ax.set_aspect("equal")
            ax.invert_yaxis()
        fig.tight_layout()
        if savedir is not None:
            try:
                Path(savedir).mkdir(parents=True, exist_ok=True)
                fig.savefig(Path(savedir) / f"pattern_seed{seed}.png", dpi=150)
            except Exception:
                plt.close(fig)
                raise
        return fig, axes

    def plot_input_patterns_mxn(self, idx_arr):
        import matplotlib.pyplot as plt

        grid = _grid(idx_arr, len(self.patterns))
        fig, axes = plt.subplots(*grid.shape, squeeze=False, figsize=(6, 6))
        for ax, token in zip(axes.flat, grid.flat):
            motif, heights, widths = self.pattern_decode(self.patterns[token])
            ax.pcolormesh(
                np.r_[0, np.cumsum(widths)], np.r_[0, np.cumsum(heights)],
                self._display(motif), cmap="gray", vmin=0, vmax=1,
            )
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.axis("off")
            ax.set_title(f"Pattern ID {token}")
        fig.tight_layout()
        return fig, axes
