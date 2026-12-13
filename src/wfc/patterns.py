"""Application-independent patch data and overlapping patch extraction."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256
import json
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .validation import pair, positive_int, validate_frequencies, validate_grid


def metadata_dict(value):
    """Copy metadata into JSON-compatible values, normalizing mapping keys."""
    if isinstance(value, Mapping):
        return {str(k): metadata_dict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [metadata_dict(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def freeze_metadata(metadata):
    copied = metadata_dict(metadata)
    if not isinstance(copied, dict):
        raise ValueError("metadata must be a mapping")
    try:
        json.dumps(copied, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("metadata must contain finite JSON-compatible values") from exc

    def freeze(value):
        if isinstance(value, dict):
            return MappingProxyType({k: freeze(v) for k, v in value.items()})
        if isinstance(value, list):
            return tuple(freeze(v) for v in value)
        return value

    return freeze(copied)


@dataclass(frozen=True, eq=False)
class PatternLibrary:
    """Ordered (K, Ny, Nx, C) integer patches, frequencies, layout, and metadata.

    The container does not select an adjacency rule or interpret channel values.
    Encoding metadata is used by output adapters, never by the solver.
    Optional source_grid records original patch anchors at extraction stride 1;
    metadata['source'] supplies its shape, boundary handling and decoding context.
    """

    patterns: np.ndarray
    frequencies: np.ndarray | None = None
    overlap: tuple[int, int] | None = None
    metadata: Mapping = field(default_factory=dict)
    source_grid: np.ndarray | None = None

    def __post_init__(self):
        patterns = np.asarray(self.patterns)
        if patterns.ndim != 4 or 0 in patterns.shape:
            raise ValueError("patterns must be a nonempty (K, Ny, Nx, C) array")
        if patterns.dtype.kind not in "iu" or np.any(patterns < 0):
            raise ValueError("patterns must contain nonnegative integers")
        patterns = np.array(patterns, order="C", copy=True)
        overlap = (
            tuple(n - 1 for n in patterns.shape[1:3]) if self.overlap is None
            else pair(self.overlap, "overlap")
        )
        if any(o < 0 or o >= n for o, n in zip(overlap, patterns.shape[1:3])):
            raise ValueError("overlap must satisfy 0 <= overlap < patch size on each axis")
        frequencies = validate_frequencies(self.frequencies, len(patterns))
        patterns.setflags(write=False)
        object.__setattr__(self, "patterns", patterns)
        object.__setattr__(self, "frequencies", frequencies)
        object.__setattr__(self, "overlap", overlap)
        metadata = freeze_metadata(self.metadata)
        object.__setattr__(self, "metadata", metadata)
        if self.source_grid is not None:
            grid = np.array(validate_grid(self.source_grid, len(patterns)), dtype=np.int64, copy=True)
            source = metadata.get("source")
            if not isinstance(source, Mapping):
                raise ValueError("source_grid requires source metadata")
            if not isinstance(source.get("shape"), tuple) or not isinstance(source.get("stride"), tuple):
                raise ValueError("source shape and stride must each contain two integers")
            shape = pair(source.get("shape"), "source shape")
            if min(shape) < 1 or not isinstance(source.get("periodic_input"), bool):
                raise ValueError("source requires a positive shape and boolean periodic_input")
            if pair(source.get("stride"), "source stride") != (1, 1):
                raise ValueError("source extraction stride must be (1, 1)")
            expected = shape if source["periodic_input"] else tuple(
                s - n + 1 for s, n in zip(shape, self.patch_size)
            )
            if grid.shape != expected:
                raise ValueError("source_grid shape does not match source shape and patch size")
            grid.setflags(write=False)
            object.__setattr__(self, "source_grid", grid)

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
        """Bind token ordering and layout, independently of weights or encoding."""
        digest = sha256()
        digest.update(repr((self.patterns.shape, self.patterns.dtype.str, self.overlap)).encode())
        digest.update(self.patterns.tobytes())
        return digest.hexdigest()


def patch_windows(sample, patch_size, periodic_input=False):
    """Yield raw array windows in row-major order without interpreting channels."""
    ny, nx = pair(patch_size, "patch_size")
    positive_int(ny, "patch height")
    positive_int(nx, "patch width")
    sample = np.asarray(sample)
    if sample.ndim == 2:
        sample = sample[..., None]
    if sample.ndim != 3 or 0 in sample.shape or sample.dtype.kind not in "iu":
        raise ValueError("sample must be a nonempty integer (H, W) or (H, W, C) array")
    if np.any(sample < 0):
        raise ValueError("sample values must be nonnegative")
    if periodic_input:
        sample = np.pad(sample, ((0, ny - 1), (0, nx - 1), (0, 0)), mode="wrap")
    if ny > sample.shape[0] or nx > sample.shape[1]:
        raise ValueError("patch size exceeds the sample; reduce it or enable periodic input")
    windows = sliding_window_view(sample, (ny, nx), axis=(0, 1))
    for row in windows:
        for window in row:
            yield np.moveaxis(window, 0, -1)


def patch_variants(patch, augment_rot_reflect=False):
    """Yield (spatially transformed patch, quarter turns), preserving patch shape."""
    if not augment_rot_reflect:
        yield patch, 0
        return
    rotations = range(4) if patch.shape[0] == patch.shape[1] else (0, 2)
    variants = [(np.rot90(patch, k), k) for k in rotations]
    yield from variants
    yield from ((np.flip(p, axis=1), k) for p, k in variants)


def collect_patterns(patches, overlap=None, metadata=None):
    """Deduplicate normalized patches in first-occurrence order and count them."""
    counts, unique = {}, []
    for patch in patches:
        key = patch.tobytes()
        if key not in counts:
            unique.append(patch.copy())
            counts[key] = 0
        counts[key] += 1
    if not unique:
        raise ValueError("no patches were extracted")
    return PatternLibrary(
        np.stack(unique), np.array(list(counts.values())), overlap, metadata or {},
    )


def with_source_grid(library, patches, shape, periodic_input=False, **source_metadata):
    """Record original-orientation windows against the final ordered library.

    Lookup happens after augmentation/deduplication so it cannot change token
    ordering or frequencies. Source windows always advance by one cell.
    """
    tokens = {patch.tobytes(): i for i, patch in enumerate(library.patterns)}
    grid_shape = shape if periodic_input else tuple(
        s - n + 1 for s, n in zip(shape, library.patch_size)
    )
    grid = np.fromiter(
        (tokens[np.asarray(patch, dtype=library.patterns.dtype).tobytes()] for patch in patches),
        dtype=np.int64,
    )
    source = dict(shape=shape, stride=(1, 1), periodic_input=bool(periodic_input), **source_metadata)
    return replace(
        library, source_grid=grid.reshape(grid_shape),
        metadata={**library.metadata, "source": source},
    )


def extract_patches(
    sample, patch_size=3, overlap=None, periodic_input=False,
    augment_rot_reflect=False, metadata=None,
):
    """Extract and count array windows with optional spatial augmentation."""
    patches = (
        variant
        for patch in patch_windows(sample, patch_size, periodic_input)
        for variant, _ in patch_variants(patch, augment_rot_reflect)
    )
    metadata = {**(metadata or {}), "augmentation": bool(augment_rot_reflect)}
    library = collect_patterns(patches, overlap, metadata)
    return with_source_grid(
        library, patch_windows(sample, patch_size, periodic_input),
        np.shape(sample)[:2], periodic_input,
    )
