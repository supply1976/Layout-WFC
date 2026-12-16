import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from wfc import PatternLibrary

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]


def encode(motif, heights, widths):
    h, w = np.meshgrid(np.pad(heights, 1), np.pad(widths, 1), indexing="ij")
    return np.stack((motif, h, w), axis=-1).astype(np.int32)


def squish_library(ny=3, nx=3):
    rng = np.random.default_rng(7)
    motif = rng.integers(0, 2, (ny + 2, nx + 2))
    heights = rng.integers(1, 3, ny)
    widths = rng.integers(1, 3, nx)
    patterns = [encode(motif[y:y + ny, x:x + nx], heights[y:y + ny - 2], widths[x:x + nx - 2]) for y in range(3) for x in range(3)]
    return PatternLibrary(np.stack(patterns), metadata={"encoding": "squish-geometry", "index_to_width": {1: 10., 2: 20.}, "index_to_height": {1: 15., 2: 25.}})


@pytest.fixture
def independent_library():
    return PatternLibrary(np.arange(3, dtype=np.uint8).reshape(3, 1, 1, 1), [1, 2, 4])


@pytest.fixture
def incompatible_library():
    return PatternLibrary(np.array([[[[0], [1]], [[1], [0]]]], dtype=np.uint8))


@pytest.fixture
def sample_root():
    return ROOT


@pytest.fixture
def cli_process(tmp_path):
    """Exercise the module entry point without requiring an editable install."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))

    def run(*arguments):
        return subprocess.run(
            [sys.executable, "-m", "wfc", *map(str, arguments)], cwd=tmp_path,
            env=env, text=True, capture_output=True, timeout=30,
        )

    return run


def write_squish(path, motif=None, widths=None, heights=None, **changes):
    import json
    from PIL import Image, PngImagePlugin

    motif = np.zeros((4, 5), dtype=bool) if motif is None else np.asarray(motif, dtype=bool)
    metadata = dict(schema="squish-geometry", version=1, unit="nm", origin="top-left",
                    widths=list(np.ones(motif.shape[1]) if widths is None else widths),
                    heights=list(np.ones(motif.shape[0]) if heights is None else heights))
    metadata.update(changes)
    info = PngImagePlugin.PngInfo()
    info.add_itxt("wfc_geometry", json.dumps(metadata))
    Image.fromarray(motif).save(path, pnginfo=info)
    return path
