import csv
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from wfc import CompatibilityTable, ContradictionError, PatternLibrary, WFCSolverEnhanced
from wfc.cli import main
from wfc.pipeline import generate
from wfc.solvers import DEFAULT_SOLVER, SOLVERS
from conftest import range_library, ROOT


def test_png_cli_saves_image_and_grids(tmp_path):
    source = tmp_path / "sample.png"
    Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8)).save(source)
    args = ["--input-mode", "png", "--input-file", str(source), "--patch-size", "2", "--periodic-input", "--output-size", "3", "4", "--seed", "0", "--output-dir", str(tmp_path / "output")]
    assert main(args) == 0
    images = list((tmp_path / "output").rglob("image_*.png"))
    assert len(images) == 1
    with Image.open(images[0]) as image:
        assert image.size == (5, 4)
    grid_path = next((tmp_path / "output").rglob("grids.npz"))
    assert "Solver: wfc_enhanced\n" in (
        grid_path.parent / "generation_summary.txt"
    ).read_text()
    with np.load(grid_path) as data:
        assert data["grids"].shape == (1, 3, 4)
        assert data["seeds"].tolist() == [0]
    cache = next((tmp_path / "output").rglob("compatibility.npz"))
    assert main(args + ["--compatibility", str(cache)]) == 0


def test_range_cli_dispatch_and_artifact_roundtrip(tmp_path):
    import matplotlib.pyplot as plt
    # Single valid tile gives a deterministic, cheap CLI fixture.
    lib = range_library()
    pixels = lib.patterns[:1].copy()
    pixels[..., 0] = 1
    source = tmp_path / "patterns.npz"
    np.savez(source, custom={"patterns": pixels}, index_to_width=dict(lib.index_to_width), index_to_height=dict(lib.index_to_height))
    before = plt.get_fignums()
    assert main(["--input-mode", "patterns", "--input-file", str(source), "--pattern-rank", "custom", "--seed", "0", "--output-dir", str(tmp_path / "output")]) == 0
    output = next((tmp_path / "output").rglob("wfc_outputs_*_patterns.npz"))
    assert "Solver: wfc_enhanced\n" in (
        output.parent / "generation_summary.txt"
    ).read_text()
    with np.load(output, allow_pickle=True) as data:
        assert set(data.files) == {"patterns", "seeds", "index_to_width", "index_to_height"}
        assert data["patterns"].shape == (1, 4, 4, 3)
        assert data["index_to_width"].item()[0] == 20
    assert plt.get_fignums() == before


@pytest.mark.parametrize("mode", ["png", "patterns"])
def test_generate_uses_enhanced_solver_by_default(
    mode, tmp_path, independent_library, monkeypatch,
):
    assert DEFAULT_SOLVER == "wfc_enhanced"
    assert SOLVERS[DEFAULT_SOLVER] is WFCSolverEnhanced
    library = independent_library
    if mode == "patterns":
        source = range_library()
        patterns = source.patterns[:1].copy()
        patterns[..., 0] = 1
        library = PatternLibrary(
            patterns, mode="patterns", index_to_width=source.index_to_width,
            index_to_height=source.index_to_height,
        )
    calls = []

    class TrackingSolver(WFCSolverEnhanced):
        def solve(self, H, W, seed=None, start_token=None):
            calls.append((H, W, seed, start_token))
            return super().solve(H, W, seed=seed, start_token=start_token)

    monkeypatch.setitem(SOLVERS, DEFAULT_SOLVER, TrackingSolver)
    result = generate(
        library, CompatibilityTable.build(library), tmp_path / mode,
        seed=0, max_attempts=1,
    )
    assert result.complete
    assert calls == [(2, 2, 0, None)]


def test_partial_results_and_seed_log(tmp_path, independent_library, monkeypatch):
    lib = independent_library
    table = CompatibilityTable.build(lib)
    class PartialSolver(SOLVERS["wfc"]):
        def solve(self, H, W, seed=None, start_token=None):
            if seed != 10:
                raise ContradictionError("forced dead end")
            return np.zeros((H, W), dtype=int)
    monkeypatch.setitem(SOLVERS, "wfc", PartialSolver)
    run = tmp_path / "run"
    result = generate(lib, table, run, solver_name="wfc", num_outputs=2, max_attempts=3, seed=10)
    assert not result.complete
    assert result.successes == 1 and result.attempts == 3
    with (run / "generation_time_log.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(row["seed"]) for row in rows] == [10, 11, 12]
    assert [row["status"] for row in rows] == ["success", "contradiction", "contradiction"]
    with np.load(run / "grids.npz") as data:
        assert data["grids"].shape == (1, 2, 2)


def test_unexpected_error_is_not_retried(tmp_path, independent_library, monkeypatch):
    calls = []
    class BrokenSolver(SOLVERS["wfc"]):
        def solve(self, *args, **kwargs):
            calls.append(1)
            raise RuntimeError("implementation error")
    monkeypatch.setitem(SOLVERS, "wfc", BrokenSolver)
    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="implementation error"):
        generate(independent_library, CompatibilityTable.build(independent_library), run, solver_name="wfc", max_attempts=4)
    assert len(calls) == 1
    assert "implementation error" in (run / "generation_time_log.csv").read_text()


def test_script_returns_nonzero_on_exhaustion(tmp_path):
    source = tmp_path / "sample.png"
    Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8)).save(source)
    command = [sys.executable, str(ROOT / "scripts/run.py"), "--input-mode", "png", "--input-file", str(source), "--patch-size", "2", "--output-size", "1", "2", "--max-attempts", "2", "--output-dir", str(tmp_path / "output")]
    result = subprocess.run(command, text=True, capture_output=True, timeout=30)
    assert result.returncode == 1, result.stderr
    assert "0/1 outputs after 2 attempts" in result.stdout


@pytest.mark.parametrize("arguments", [["--patch-size", "2"], ["--overlap", "1"], ["--periodic-input"]])
def test_mode_specific_flags_rejected(arguments, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--input-mode", "patterns", "--input-file", "missing.npz", "--output-dir", str(tmp_path), *arguments])
    assert exc.value.code == 2


def test_numpy_seed_budget_does_not_wrap(tmp_path, independent_library):
    with pytest.raises(ValueError, match="attempt budget"):
        generate(
            independent_library, CompatibilityTable.build(independent_library),
            tmp_path / "run", seed=np.int64(2**63 - 1), max_attempts=2,
        )
    assert not (tmp_path / "run").exists()
