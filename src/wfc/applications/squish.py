"""Squish geometry, wildcard patch extraction, wildcard adjacency, and output."""

from dataclasses import dataclass
import json
from typing import Mapping

import numpy as np

from ..compatibility import UP, DOWN, LEFT, RIGHT, edge, matrices_from_signatures
from ..outputs import DecodedImage, PNGOutputAdapter, stitch_overlaps
from ..patterns import collect_patterns, patch_variants, patch_windows, with_source_grid
from ..validation import pair, validate_grid


def validate_encoded_patterns(patterns):
    p = np.asarray(patterns)
    if (
        p.ndim != 4 or p.shape[-1] != 3 or min(p.shape[:3]) == 0
        or min(p.shape[1:3]) < 3 or p.dtype.kind not in "iu" or np.any(p < 0)
    ):
        raise ValueError("squish patterns require nonnegative integer (K, Ny>=3, Nx>=3, 3) values")
    if not np.all((p[..., 0] == 0) | (p[..., 0] == 1)):
        raise ValueError("squish motifs must be binary")
    if (
        not np.all(p[..., 1] == p[:, :, :1, 1])
        or not np.all(p[..., 2] == p[:, :1, :, 2])
    ):
        raise ValueError("height IDs must be constant along rows and width IDs along columns")
    if (
        np.any(p[:, [0, -1], :, 1]) or np.any(p[:, :, [0, -1], 2])
        or np.any(p[:, 1:-1, 1:-1, 1:] == 0)
    ):
        raise ValueError("dimension IDs must be positive inside, with zero wildcard boundaries")


def validate_squish_library(library):
    validate_encoded_patterns(library.patterns)
    if library.overlap != tuple(n - 1 for n in library.patch_size):
        raise ValueError("squish patterns require maximum overlap (Ny-1, Nx-1)")


class SquishWildcardRule:
    name = "squish-wildcard"
    version = 1
    parameters = {}

    def build(self, library):
        validate_squish_library(library)
        overlap = tuple(o - 2 for o in library.overlap)

        def signature(pattern, direction):
            motif = edge(pattern[..., 0], direction, library.overlap).tobytes()
            inner = pattern[1:-1, 1:-1, 1:]
            if direction in (UP, DOWN) and overlap[0] == 0:
                dimensions = inner[..., 1]
            elif direction in (LEFT, RIGHT) and overlap[1] == 0:
                dimensions = inner[..., 0]
            else:
                dimensions = edge(inner, direction, overlap)
            return motif, dimensions.tobytes()

        return matrices_from_signatures(library, signature)


@dataclass(frozen=True, eq=False)
class SquishGeometry:
    """A binary motif on a non-uniform grid, with its origin at the top-left."""

    motif: np.ndarray
    heights: np.ndarray
    widths: np.ndarray

    def __post_init__(self):
        motif = np.asarray(self.motif)
        if (
            motif.ndim != 2 or 0 in motif.shape or motif.dtype.kind not in "biuf"
            or not np.all((motif == 0) | (motif == 1))
        ):
            raise ValueError("motif must be a nonempty 2D binary array")
        motif = motif.astype(np.uint8, copy=True)
        motif.setflags(write=False)
        object.__setattr__(self, "motif", motif)
        for name, length in (("heights", motif.shape[0]), ("widths", motif.shape[1])):
            values = np.asarray(getattr(self, name))
            if values.ndim != 1 or values.shape != (length,):
                axis = "rows" if name == "heights" else "columns"
                raise ValueError(f"{name} must be a 1D vector matching motif {axis} ({length})")
            if values.dtype.kind not in "iuf":
                raise ValueError(f"{name} must contain finite numeric dimensions")
            original = values
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                values = values.astype(np.float64, copy=True)
            if (not np.isfinite(values).all() or np.any(values < 0)
                    or np.any((original != 0) & (values == 0))):
                raise ValueError(f"{name} must be finite and nonnegative, representable as float64")
            if np.any(values[1:-1] == 0):
                raise ValueError(f"{name}: only outer dimensions may be 0; interior dimensions must be positive")
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    def to_bbox_list(self, *, origin="top-left"):
        """Return [x0, y0, x1, y1]; request bottom-left explicitly for GDS."""
        if origin not in ("top-left", "bottom-left"):
            raise ValueError("origin must be top-left or bottom-left")
        motif, heights = self.motif, self.heights
        if origin == "bottom-left":
            motif, heights = motif[::-1], heights[::-1]
        ys, xs = np.r_[0, np.cumsum(heights)], np.r_[0, np.cumsum(self.widths)]
        return [
            [float(xs[x]), float(ys[y]), float(xs[x + 1]), float(ys[y + 1])]
            for y, x in zip(*np.where(motif == 1))
            if self.widths[x] > 0 and heights[y] > 0
        ]


def load_squish(path):
    """Load binary PNG and the squish-geometry v1 iTXt metadata."""
    from ..sources import read_png

    pixels, text = read_png(path)
    if pixels.shape[-1] != 1:
        raise ValueError("squish-wildcard requires a binary grayscale PNG")
    pixels = pixels[..., 0]
    if not (np.all((pixels == 0) | (pixels == 255))
            or np.all((pixels == 0) | (pixels == 1))):
        raise ValueError("squish-wildcard requires binary pixels")
    if "wfc_geometry" not in text:
        raise ValueError("squish-wildcard requires wfc_geometry metadata")
    try:
        metadata = json.loads(text["wfc_geometry"])
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid wfc_geometry JSON") from exc
    if not isinstance(metadata, dict) or metadata.get("schema") != "squish-geometry":
        raise ValueError("expected squish-geometry schema")
    if type(metadata.get("version")) is not int or metadata["version"] != 1:
        raise ValueError("unsupported squish-geometry version; expected 1")
    if metadata.get("unit") != "nm" or metadata.get("origin") != "top-left":
        raise ValueError("squish-geometry requires unit nm and origin top-left")
    for key in ("widths", "heights"):
        values = metadata.get(key)
        if not isinstance(values, list) or not all(type(v) in (int, float) for v in values):
            raise ValueError(f"{key} must be an array of finite numeric dimensions")
    try:
        return SquishGeometry(pixels != 0, metadata["heights"], metadata["widths"])
    except (TypeError, OverflowError) as exc:
        raise ValueError("invalid squish dimensions") from exc


def extract_squish_png(path, **options):
    return extract_squish(load_squish(path), **options)


def encode_squish(sample, *, shared_dimensions=False):
    """Encode [motif, height_id, width_id], assigning exact unique sizes IDs >= 1.

    Shared dimension dictionaries let quarter-turn augmentation exchange axes
    without confusing independent height and width IDs. No size quantization.
    """
    if shared_dimensions:
        height_values = width_values = np.unique(np.r_[sample.heights, sample.widths])
    else:
        height_values, width_values = np.unique(sample.heights), np.unique(sample.widths)
    height_values = height_values[height_values > 0]
    width_values = width_values[width_values > 0]
    height_ids = np.where(sample.heights == 0, 0, np.searchsorted(height_values, sample.heights) + 1)
    width_ids = np.where(sample.widths == 0, 0, np.searchsorted(width_values, sample.widths) + 1)
    encoded = np.empty((*sample.motif.shape, 3), dtype=np.int64)
    encoded[..., 0] = sample.motif
    encoded[..., 1] = height_ids[:, None]
    encoded[..., 2] = width_ids[None, :]
    metadata = dict(
        encoding="squish-geometry", origin="top-left", unit="nm",
        index_to_height={i + 1: float(v) for i, v in enumerate(height_values)},
        index_to_width={i + 1: float(v) for i, v in enumerate(width_values)},
    )
    return encoded, metadata


def extract_squish(
    sample, patch_size=3, overlap=None, periodic_input=False, augment_rot_reflect=False,
):
    """Extract squish patches, masking wildcard dimensions before deduplication."""
    shape = pair(patch_size, "patch_size")
    if min(shape) < 3:
        raise ValueError("squish patch size must be at least 3 on each axis")
    if periodic_input and (np.any(sample.widths == 0) or np.any(sample.heights == 0)):
        raise ValueError("periodic input cannot wrap dynamic outer dimensions into patch interiors")
    if overlap is not None and pair(overlap, "overlap") != tuple(n - 1 for n in shape):
        raise ValueError("squish-wildcard requires maximum overlap (Ny-1, Nx-1)")
    encoded, metadata = encode_squish(
        sample, shared_dimensions=augment_rot_reflect and shape[0] == shape[1],
    )
    metadata["augmentation"] = bool(augment_rot_reflect)

    def normalized_patches(augment):
        for patch in patch_windows(encoded, shape, periodic_input):
            for variant, turns in patch_variants(patch, augment):
                variant = variant.copy()
                if turns % 2:
                    variant[..., [1, 2]] = variant[..., [2, 1]]
                variant[[0, -1], :, 1] = 0
                variant[:, [0, -1], 2] = 0
                yield variant

    library = collect_patterns(normalized_patches(augment_rot_reflect), overlap, metadata)
    return with_source_grid(
        library, normalized_patches(False), sample.motif.shape, periodic_input,
        boundary_heights=sample.heights[[0, -1]],
        boundary_widths=sample.widths[[0, -1]],
    )


def reconstruct_squish_input(library):
    """Restore source geometry, including dimensions masked at its outer edges."""
    source = library.metadata["source"]
    adapter = SquishOutputAdapter()
    encoded = adapter.reconstruct(library, library.source_grid)
    decoded = decode_squish(encoded, library.metadata)
    dimensions = []
    for name, values, length in zip(
        ("heights", "widths"), (decoded.heights[1:-1], decoded.widths[1:-1]), source["shape"],
    ):
        boundary = np.asarray(source.get(f"boundary_{name}"), dtype=float)
        if boundary.shape != (2,) or not np.isfinite(boundary).all() or np.any(boundary < 0):
            raise ValueError(f"source reconstruction requires finite nonnegative boundary_{name}")
        # For periodic input, the decoded interior includes the wrapped tail.
        # The first source cell is still masked; retain its recorded dimension.
        restored = np.r_[boundary[0], values, boundary[1]][:length]
        if restored[-1] != boundary[1]:
            raise ValueError(f"source boundary_{name} conflicts with reconstructed dimensions")
        dimensions.append(restored)
    h, w = source["shape"]
    return SquishGeometry(encoded[:h, :w, 0], *dimensions)


class SquishOutputAdapter(PNGOutputAdapter):
    name = "squish-geometry"

    def reconstruct(self, library, grid):
        validate_squish_library(library)
        patterns = library.patterns
        grid = validate_grid(grid, library.K)
        ny, nx = library.patch_size
        motif = stitch_overlaps(patterns[..., :1], grid, (1, 1))[..., 0]
        widths = np.concatenate([
            patterns[grid[0, 0], 1, 1:-1, 2], patterns[grid[0, 1:], 1, -2, 2],
        ])
        heights = np.concatenate([
            patterns[grid[0, 0], 1:-1, 1, 1], patterns[grid[1:, 0], -2, 1, 1],
        ])
        enc_h, enc_w = np.meshgrid(np.pad(heights, 1), np.pad(widths, 1), indexing="ij")
        output = np.stack((motif, enc_h, enc_w), axis=-1)
        for y, row in enumerate(grid):
            for x, token in enumerate(row):
                if not np.array_equal(
                    output[y + 1:y + ny - 1, x + 1:x + nx - 1, 1:],
                    patterns[token, 1:-1, 1:-1, 1:],
                ):
                    raise ValueError("cannot reconstruct conflicting squish dimensions")
        return output

    def decode(self, reconstructed, metadata):
        geometry = decode_squish(reconstructed, metadata)
        return DecodedImage(geometry.motif.astype(bool), {"wfc_geometry": {
            "schema": "squish-geometry", "version": 1, "unit": "nm", "origin": "top-left",
            "widths": geometry.widths.tolist(), "heights": geometry.heights.tolist(),
        }})


def decode_squish(reconstructed, metadata):
    """Decode all cells, retaining the dynamic outer dimensions as zeros."""
    pattern = np.asarray(reconstructed)
    validate_encoded_patterns(pattern[None])
    dimensions = []
    for ids, name in (
        (pattern[1:-1, 0, 1], "index_to_height"),
        (pattern[0, 1:-1, 2], "index_to_width"),
    ):
        values = metadata.get(name)
        if not isinstance(values, Mapping):
            raise ValueError(f"squish decoding requires {name} metadata")
        try:
            mapping = {int(key): float(value) for key, value in values.items()}
            sizes = np.array([mapping[int(i)] for i in ids], dtype=float)
        except (TypeError, ValueError, OverflowError, KeyError) as exc:
            raise ValueError(f"invalid or missing {name} dimension mapping") from exc
        if not np.isfinite(sizes).all() or np.any(sizes <= 0):
            raise ValueError("decoded interior dimensions must be finite and positive")
        dimensions.append(np.pad(sizes, 1))
    return SquishGeometry(pattern[..., 0], *dimensions)
