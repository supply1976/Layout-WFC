"""Shared, pickle-free NPZ loading with consistent parse errors."""

from contextlib import contextmanager
from zipfile import BadZipFile
import zlib

import numpy as np


@contextmanager
def open_npz(path):
    """Normalize errors opening an archive or lazily reading one of its arrays."""
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError(f"expected an NPZ archive: {path}")
        with archive:
            yield archive
    except (EOFError, BadZipFile, zlib.error) as exc:
        raise ValueError(f"invalid NPZ archive {path}: {exc}") from exc
