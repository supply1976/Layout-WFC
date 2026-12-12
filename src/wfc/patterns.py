"""Validated pattern data and the two supported input formats."""

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


def positive_int(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def pair(value, name):
    """Normalize an integer or pair without silently truncating floats."""
    try:
        values = (value, value) if isinstance(value, (int, np.integer)) else tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer or a pair of integers") from exc
    if len(values) != 2 or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in values
    ):
        raise ValueError(f"{name} must be an integer or a pair of integers")
    return tuple(int(v) for v in values)


@dataclass(frozen=True, eq=False)
class PatternLibrary:
    """Ordered (K, Ny, Nx, C) patches and their occurrence frequencies.

    Range channels are motif, height ID, width ID. Arrays and mappings are
    copied so changes to caller-owned data cannot invalidate compatibility.
    """

    patterns: np.ndarray
    frequencies: np.ndarray | None = None
    overlap: tuple[int, int] | None = None
    mode: str = "png"
    index_to_width: Mapping | None = None
    index_to_height: Mapping | None = None

    def __post_init__(self):
        p = np.asarray(self.patterns)
        if p.ndim != 4 or any(n == 0 for n in p.shape):
            raise ValueError("patterns must be a nonempty (K, Ny, Nx, C) array")
        if self.mode not in ("png", "patterns"):
            raise ValueError("mode must be 'png' or 'patterns'")
        if not np.issubdtype(p.dtype, np.integer) or np.any(p < 0):
            raise ValueError("patterns must contain nonnegative integers")
        if self.mode == "png":
            if p.shape[-1] not in (1, 3, 4) or np.any(p > 255):
                raise ValueError("PNG patterns require 1, 3, or 4 channels of 8-bit pixels")
            p = np.array(p, dtype=np.uint8, order="C", copy=True)
        else:
            if (
                p.shape[-1] != 3 or min(p.shape[1:3]) < 3
                or np.any(p > np.iinfo(np.int32).max)
            ):
                raise ValueError("range patterns require (K, Ny>=3, Nx>=3, 3) int32 values")
            p = np.array(p, dtype=np.int32, order="C", copy=True)
            self._validate_range(p)
        ov = (
            tuple(n - 1 for n in p.shape[1:3]) if self.overlap is None
            else pair(self.overlap, "overlap")
        )
        if any(o < 0 or o >= n for o, n in zip(ov, p.shape[1:3])):
            raise ValueError("overlap must satisfy 0 <= overlap < patch size on each axis")
        if self.mode == "patterns" and ov != tuple(n - 1 for n in p.shape[1:3]):
            raise ValueError("range patterns require maximum overlap (Ny-1, Nx-1)")
        f = (
            np.ones(len(p), dtype=np.float64) if self.frequencies is None
            else np.array(self.frequencies, dtype=np.float64, copy=True)
        )
        if f.shape != (len(p),) or not np.all(np.isfinite(f)) or np.any(f <= 0):
            raise ValueError("frequencies must have shape (K,) and contain finite positive values")
        p.setflags(write=False)
        f.setflags(write=False)
        object.__setattr__(self, "patterns", p)
        object.__setattr__(self, "frequencies", f)
        object.__setattr__(self, "overlap", ov)
        for name in ("index_to_width", "index_to_height"):
            mapping = getattr(self, name)
            if mapping is not None:
                object.__setattr__(self, name, MappingProxyType(dict(mapping)))

    def _validate_range(self, p):
        if not np.all((p[..., 0] == 0) | (p[..., 0] == 1)):
            raise ValueError("range motifs must be binary")
        if (
            not np.all(p[..., 1] == p[:, :, :1, 1])
            or not np.all(p[..., 2] == p[:, :1, :, 2])
        ):
            raise ValueError("height IDs must be constant along rows and width IDs along columns")
        if (
            np.any(p[:, [0, -1], :, 1]) or np.any(p[:, :, [0, -1], 2])
            or np.any(p[:, 1:-1, 1:-1, 1:] == 0)
        ):
            raise ValueError("range dimension IDs must be positive inside, with zero context boundaries")
        for channel, name in ((1, "index_to_height"), (2, "index_to_width")):
            mapping = getattr(self, name)
            if not isinstance(mapping, Mapping):
                raise ValueError(f"{name} must be a dimension mapping")
            ids = np.unique(p[..., channel])
            for key in ids[ids != 0]:
                if key not in mapping or not np.isfinite(mapping[key]) or mapping[key] <= 0:
                    raise ValueError(f"{name} is missing a finite positive dimension for ID {key}")

    @property
    def K(self):
        return len(self.patterns)

    @property
    def patch_size(self):
        return self.patterns.shape[1:3]

    @property
    def stride(self):
        return tuple(n - o for n, o in zip(self.patch_size, self.overlap))

    @cached_property
    def fingerprint(self):
        digest = sha256()
        metadata = (self.mode, self.patterns.shape, self.patterns.dtype.str, self.overlap)
        digest.update(repr(metadata).encode())
        digest.update(self.patterns.tobytes())
        return digest.hexdigest()

    @classmethod
    def from_png(
        cls, path, patch_size=3, overlap=None, periodic_input=False,
        augment_rot_reflect=False,
    ):
        ny, nx = pair(patch_size, "patch_size")
        positive_int(ny, "patch height")
        positive_int(nx, "patch width")
        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError("png mode requires a PNG image")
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
        if sample.ndim == 2:
            sample = sample[..., None]
        if periodic_input:
            sample = np.pad(sample, ((0, ny - 1), (0, nx - 1), (0, 0)), mode="wrap")
        if ny > sample.shape[0] or nx > sample.shape[1]:
            raise ValueError("patch size exceeds the image; reduce it or enable periodic input")
        channels = sample.shape[-1]
        windows = sliding_window_view(sample, (ny, nx, channels))
        counts = {}
        for row in windows:
            for window in row:
                patch = window[0]
                variants = [patch]
                if augment_rot_reflect:
                    rotations = range(4) if ny == nx else (0, 2)
                    variants = [np.rot90(patch, k) for k in rotations]
                    variants += [np.flip(p, axis=1) for p in variants]
                for variant in variants:
                    key = variant.tobytes()
                    counts[key] = counts.get(key, 0) + 1
        patterns = np.stack([
            np.frombuffer(k, dtype=np.uint8).reshape(ny, nx, channels) for k in counts
        ])
        return cls(patterns, np.array(list(counts.values())), overlap=overlap)

    @classmethod
    def from_npz(cls, path, pattern_rank="3x3_complete"):
        """Read the existing object-dictionary archive; load only trusted NPZ files."""
        if not str(path).lower().endswith(".npz"):
            raise ValueError("patterns mode requires an .npz file")
        archive = np.load(path, allow_pickle=True)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("patterns mode requires an NPZ archive")
        with archive as data:
            if pattern_rank not in data:
                ranks = [k for k in data.files if k not in ("index_to_width", "index_to_height")]
                raise ValueError(f"unknown pattern rank {pattern_rank!r}; available: {', '.join(ranks)}")
            def dictionary(key):
                value = data[key]
                if value.shape != () or value.dtype != object:
                    raise ValueError(f"archive entry {key!r} must contain a scalar dictionary")
                value = value.item()
                if not isinstance(value, Mapping):
                    raise ValueError(f"archive entry {key!r} must contain a dictionary")
                return value

            try:
                entry = dictionary(pattern_rank)
                return cls(
                    entry["patterns"], entry.get("freqs"), mode="patterns",
                    index_to_width=dictionary("index_to_width"),
                    index_to_height=dictionary("index_to_height"),
                )
            except (KeyError, AttributeError, TypeError) as exc:
                raise ValueError("invalid range archive: expected patterns and dimension mapping dictionaries") from exc
