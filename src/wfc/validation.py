"""Validation shared by data containers, solvers, and reconstruction."""

import numpy as np


def positive_int(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer)) or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def pair(value, name):
    try:
        values = (value, value) if isinstance(value, (int, np.integer)) else tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer or a pair of integers") from exc
    if len(values) != 2 or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
        for v in values
    ):
        raise ValueError(f"{name} must be an integer or a pair of integers")
    return tuple(int(v) for v in values)


def validate_frequencies(frequencies, count):
    values = (
        np.ones(count, dtype=np.float64) if frequencies is None
        else np.array(frequencies, dtype=np.float64, copy=True)
    )
    if (
        values.shape != (count,) or not np.all(np.isfinite(values))
        or np.any(values <= 0)
    ):
        raise ValueError("frequencies must have shape (K,) and contain finite positive values")
    values.setflags(write=False)
    return values


def validate_grid(grid, count):
    grid = np.asarray(grid)
    if (
        grid.ndim != 2 or 0 in grid.shape or grid.dtype.kind not in "iu"
        or np.any(grid < 0) or np.any(grid >= count)
    ):
        raise ValueError("grid must be a nonempty integer matrix of valid token IDs")
    return grid


def validate_grid_batch(grids, seeds, count):
    grids, seeds = np.asarray(grids), np.asarray(seeds)
    if grids.ndim != 3 or 0 in grids.shape:
        raise ValueError("grids must be a nonempty (B, H, W) array")
    if (
        seeds.shape != (len(grids),) or seeds.dtype.kind not in "iu"
        or np.any(seeds < 0) or np.any(seeds > np.iinfo(np.int64).max)
    ):
        raise ValueError("seeds must contain one nonnegative int64 seed per grid")
    if np.unique(seeds).size != len(seeds):
        raise ValueError("seeds must be unique within a batch to prevent output overwrites")
    for grid in grids:
        validate_grid(grid, count)
    return grids, seeds.astype(np.int64)
