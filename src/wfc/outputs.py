"""Application-specific decoding and a shared PNG renderer/writer."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Mapping, Protocol

import numpy as np
from PIL import Image, PngImagePlugin

from .patterns import metadata_dict
from .validation import validate_grid


@dataclass(frozen=True)
class DecodedImage:
    pixels: np.ndarray
    png_metadata: Mapping = field(default_factory=dict)

    def to_pil(self):
        pixels = np.asarray(self.pixels)
        if pixels.ndim == 3 and pixels.shape[-1] == 1:
            pixels = pixels[..., 0]
        if pixels.ndim == 2 and np.all((pixels == 0) | (pixels == 255)):
            pixels = pixels.astype(bool)
        return Image.fromarray(pixels)


class OutputAdapter(Protocol):
    name: str

    def reconstruct(self, library, grid): ...

    def decode(self, reconstructed, metadata) -> DecodedImage: ...

    def render(self, decoded, seed, directory, show_plots=False): ...

    def export(self, decoded, seed, directory): ...


class PNGOutputAdapter:
    """Shared output stages: optional interactive display and lossless PNG save."""

    def render(self, decoded, seed, directory, show_plots=False):
        if not show_plots:
            return None
        import matplotlib.pyplot as plt

        image = decoded.to_pil()
        fig, ax = plt.subplots()
        try:
            ax.imshow(image, cmap="gray" if image.mode in ("1", "L") else None)
            ax.set_title(f"WFC output, seed={seed}")
            ax.axis("off")
        except Exception:
            plt.close(fig)
            raise
        return fig

    def export(self, decoded, seed, directory):
        directory = Path(directory) / "images"
        directory.mkdir(parents=True, exist_ok=True)
        info = PngImagePlugin.PngInfo()
        for key, value in decoded.png_metadata.items():
            info.add_itxt(key, json.dumps(metadata_dict(value), allow_nan=False))
        path = directory / f"image_seed{int(seed)}.png"
        image = decoded.to_pil()
        image.save(path, pnginfo=info)
        return path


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


class PixelOutputAdapter(PNGOutputAdapter):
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
        return DecodedImage(pixels.astype(np.uint8, copy=True))
