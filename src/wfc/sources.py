"""PNG samples and in-memory reconstruction of their source token grids."""

from pathlib import Path

import numpy as np
from PIL import Image

from .patterns import extract_patches


def read_png(path):
    """Read normalized pixels and detached text metadata without interpreting it."""
    if Path(path).suffix.lower() != ".png":
        raise ValueError("--sample requires a PNG image")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("--sample requires a PNG image")
        image.load()
        text = dict(image.text)
        if image.mode in ("P", "PA", "LA"):
            has_alpha = "A" in image.mode or "transparency" in image.info
            image = image.convert("RGBA" if has_alpha else "RGB")
        elif image.mode == "1":
            # Bilevel inputs encode motif occupancy; ignore any transparency key.
            image = image.convert("L")
        elif "transparency" in image.info:
            image = image.convert("RGBA")
        if image.mode not in ("L", "RGB", "RGBA"):
            raise ValueError(f"unsupported PNG pixel mode: {image.mode}; use an 8-bit image")
        sample = np.array(image)
    return (sample[..., None] if sample.ndim == 2 else sample), text


def load_png(path):
    return read_png(path)[0]


def extract_png(path, **extraction_options):
    # Geometry metadata has no effect on pixel encoding, including invalid JSON.
    return extract_patches(
        load_png(path), metadata={"encoding": "pixels"}, **extraction_options,
    )


def extract_sample(path, *, rule="overlap", **extraction_options):
    """Select preparation before extracting patches; only PNG samples are accepted."""
    from .modes import get_rule_spec

    return get_rule_spec(rule).extract(path, **extraction_options)


def reconstruct_input(library):
    """Restore the original pixels or Squish geometry, including source boundaries."""
    if library.source_grid is None:
        raise ValueError("original input positions are unavailable; extract the sample again")
    if library.metadata.get("encoding") == "squish-geometry":
        from .applications.squish import reconstruct_squish_input

        return reconstruct_squish_input(library)
    from .outputs import stitch_overlaps

    h, w = library.metadata["source"]["shape"]
    return stitch_overlaps(library.patterns, library.source_grid, (1, 1))[:h, :w].copy()
