"""Image input, portable patch archives, and library-bound token grids."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .archives import open_npz
from .patterns import PatternLibrary, extract_patches, metadata_dict
from .validation import validate_grid_batch

PATCH_SCHEMA_VERSION = 1
GRID_SCHEMA_VERSION = 1


def load_png(path):
    """Read an 8-bit PNG into an (H, W, C) pixel array."""
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("--sample requires a PNG image")
        if image.mode in ("P", "PA", "LA"):
            has_alpha = "A" in image.mode or "transparency" in image.info
            image = image.convert("RGBA" if has_alpha else "RGB")
        elif image.mode == "1":
            image = image.convert("L")
        elif "transparency" in image.info:
            image = image.convert("RGBA")
        if image.mode not in ("L", "RGB", "RGBA"):
            raise ValueError(f"unsupported PNG pixel mode: {image.mode}; use an 8-bit image")
        sample = np.array(image)
    return sample[..., None] if sample.ndim == 2 else sample


def extract_png(path, **extraction_options):
    return extract_patches(
        load_png(path), metadata={"encoding": "pixels"}, **extraction_options,
    )


def save_patches(path, library):
    metadata = dict(version=PATCH_SCHEMA_VERSION, library=metadata_dict(library.metadata))
    optional = {} if library.source_grid is None else {"source_grid": library.source_grid}
    np.savez_compressed(
        path, patterns=library.patterns, freqs=library.frequencies,
        overlap=np.asarray(library.overlap),
        metadata=np.array(json.dumps(metadata, allow_nan=False)),
        **optional,
    )


def extract_sample(path, **extraction_options):
    """Extract pixels from a PNG or range-encoded patches from a squish NPZ."""
    suffix = Path(path).suffix.lower()
    if suffix == ".png":
        return extract_png(path, **extraction_options)
    if suffix == ".npz":
        from .applications.range_patterns import extract_squish, load_squish

        return extract_squish(load_squish(path), **extraction_options)
    raise ValueError("--sample requires a PNG image or a squish NPZ")


def load_patches(path, overlap=None):
    """Read a portable patch archive written by save_patches (without pickle)."""
    if Path(path).suffix.lower() != ".npz":
        raise ValueError("patches must be stored in an .npz archive")
    try:
        with open_npz(path) as data:
            spec = json.loads(str(data["metadata"].item()))
            if spec["version"] != PATCH_SCHEMA_VERSION:
                raise ValueError("unsupported patches archive version")
            return PatternLibrary(
                data["patterns"], data["freqs"],
                overlap if overlap is not None else data["overlap"].tolist(),
                spec["library"],
                source_grid=data["source_grid"] if "source_grid" in data.files else None,
            )
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid patches archive: expected patterns, freqs, overlap and JSON metadata") from exc


def reconstruct_input(library):
    """Restore the full source: pixels/array channels or a squish RangeGeometry.

    Source positions use stride 1 independently of generation overlap. Periodic
    extensions are cropped to the original shape; augmentation is not applied.
    Requires provenance recorded during extraction, including squish boundaries.
    """
    if library.source_grid is None:
        raise ValueError("original input positions are unavailable; extract the sample again")
    if library.metadata.get("encoding") == "range":
        from .applications.range_patterns import reconstruct_squish_input

        return reconstruct_squish_input(library)
    from .outputs import stitch_overlaps

    h, w = library.metadata["source"]["shape"]
    return stitch_overlaps(library.patterns, library.source_grid, (1, 1))[:h, :w].copy()


def save_input_grid(path, library):
    """Write inspectable source token IDs; comment headers keep np.loadtxt usable."""
    if library.source_grid is None:
        raise ValueError("original input positions are unavailable; extract the sample again")
    source = library.metadata["source"]
    grid = library.source_grid
    width = len(str(max(library.K - 1, grid.shape[1] - 1)))
    header = "\n".join([
        "Original input token grid (original orientation, top-left origin)",
        "Token IDs, rows and columns are 0-based; first data row is row 0.",
        "grid[y, x] identifies the source patch with top-left anchor (y, x).",
        "Use an ID with --start-token to pin the generated top-left patch.",
        "For squish output, the first physical cell is patch[1, 1] after border removal.",
        f"source_shape: {tuple(source['shape'])}",
        f"grid_shape: {grid.shape}",
        f"patch_size: {library.patch_size}",
        f"extraction_stride: {tuple(source['stride'])}",
        f"generation_stride: {library.stride}",
        f"periodic_input: {source['periodic_input']}",
        f"augmentation: {library.metadata.get('augmentation', 'unknown')}",
        f"library_fingerprint: {library.fingerprint}",
        "Full reconstruction: reconstruct_input(load_patches('patches.npz')).",
        "Keep this TXT with its patches.npz; IDs require that ordered library.",
        f"library_metadata: {json.dumps(metadata_dict(library.metadata), allow_nan=False)}",
        "columns: " + " ".join(f"{x:{width}d}" for x in range(grid.shape[1])),
    ])
    np.savetxt(path, grid, fmt=f"%{width}d", header=header, encoding="utf-8")


def save_grids(path, grids, seeds, library):
    grids, seeds = validate_grid_batch(grids, seeds, library.K)
    metadata = dict(version=GRID_SCHEMA_VERSION, fingerprint=library.fingerprint)
    np.savez_compressed(
        path, grids=grids, seeds=seeds,
        metadata=np.array(json.dumps(metadata)),
    )


def load_grids(path, library):
    try:
        with open_npz(path) as data:
            metadata = json.loads(str(data["metadata"].item()))
            if metadata["version"] != GRID_SCHEMA_VERSION:
                raise ValueError("unsupported grids archive version")
            if metadata["fingerprint"] != library.fingerprint:
                raise ValueError("grids do not match the ordered patches/layout")
            return validate_grid_batch(data["grids"], data["seeds"], library.K)
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid grids archive") from exc
