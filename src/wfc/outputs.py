"""Explicit reconstruction, decoding, and rendering interfaces."""

from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from .validation import validate_grid


class OutputAdapter(Protocol):
    name: str

    def reconstruct(self, library, grid):
        """Return the assembled numeric data addressed by token IDs."""
        ...

    def decode(self, reconstructed, metadata):
        """Interpret numeric channels using application metadata."""
        ...

    def render(self, decoded, seed, directory, show_plots=False):
        """Save a visualization; return an open figure only for interactive use."""
        ...

    def export(self, decoded, seed, directory):
        """Save one decoded output before processing the next grid."""
        ...


def stitch_overlaps(patterns, grid, stride):
    grid = validate_grid(grid, len(patterns))
    ny, nx, channels = patterns.shape[1:]
    sy, sx = stride
    shape = (ny + (grid.shape[0] - 1) * sy, nx + (grid.shape[1] - 1) * sx)
    output = np.zeros((*shape, channels), dtype=patterns.dtype)
    occupied = np.zeros(shape, dtype=bool)
    for y, row in enumerate(grid):
        for x, token in enumerate(row):
            ys, xs = slice(y * sy, y * sy + ny), slice(x * sx, x * sx + nx)
            patch = patterns[token]
            existing, mask = output[ys, xs], occupied[ys, xs]
            if not np.array_equal(existing[mask], patch[mask]):
                raise ValueError("cannot reconstruct patches with conflicting overlaps")
            existing[:] = patch
            occupied[ys, xs] = True
    return output


class PixelOutputAdapter:
    name = "pixels"

    def reconstruct(self, library, grid):
        return stitch_overlaps(library.patterns, grid, library.stride)

    def decode(self, reconstructed, metadata):
        pixels = np.asarray(reconstructed)
        if (
            pixels.ndim != 3 or 0 in pixels.shape or pixels.shape[-1] not in (1, 3, 4)
            or pixels.dtype.kind not in "iu" or np.any(pixels < 0) or np.any(pixels > 255)
        ):
            raise ValueError("pixel decoding requires 1, 3, or 4 channels of 8-bit pixels")
        return pixels.astype(np.uint8, copy=True)

    def render(self, decoded, seed, directory, show_plots=False):
        directory = Path(directory) / "images"
        directory.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(decoded[..., 0] if decoded.shape[-1] == 1 else decoded)
        image.save(directory / f"image_seed{seed}.png")
        if show_plots:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            ax.imshow(image, cmap="gray" if image.mode == "L" else None)
            ax.set_title(f"WFC output, seed={seed}")
            ax.axis("off")
            return fig
        return None

    def export(self, decoded, seed, directory):
        # Pixel data is already exported losslessly in the PNG files.
        return None
