import csv
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from wfc import build_compatibility, PixelOutputAdapter, RangeOutputAdapter, ContradictionError, PatternLibrary, WFCSolverEnhanced
from wfc.cli import main
from wfc.pipeline import generate
from wfc.solvers import DEFAULT_SOLVER, SOLVERS
from conftest import range_library, ROOT


def test_png_cli_saves_image_and_grids(tmp_path):
    source = tmp_path / "sample.png"
    Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8)).save(source)
    args = ["generate", "--sample", str(source), "--patch-size", "2", "--periodic-input", "--output-size", "3", "4", "--seed", "0", "--output-dir", str(tmp_path / "output")]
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
    from wfc import load_squish

    source = tmp_path / "sample.npz"
    np.savez(source, motif=np.ones((4, 5), dtype=np.uint8),
             widths=np.full(5, 10.), heights=np.full(4, 15.))
    before = plt.get_fignums()
    assert main(["generate", "--sample", str(source), "--rule", "range", "--seed", "0",
                 "--output-dir", str(tmp_path / "output")]) == 0
    output = next((tmp_path / "output").rglob("squish_patterns/pattern_seed*.npz"))
    assert "Solver: wfc_enhanced\n" in (output.parent.parent / "generation_summary.txt").read_text()
    decoded = load_squish(output)
    assert decoded.motif.shape == (2, 2)
    assert decoded.widths.tolist() == [10., 10.]
    assert decoded.heights.tolist() == [15., 15.]
    with np.load(output, allow_pickle=False) as data:
        assert set(data.files) == {"motif", "widths", "heights"}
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
            patterns, metadata=source.metadata,
        )
    from wfc import RangeRule
    rule = RangeRule() if mode == "patterns" else None
    output = RangeOutputAdapter() if mode == "patterns" else PixelOutputAdapter()
    calls = []

    class TrackingSolver(WFCSolverEnhanced):
        def solve(self, H, W, seed=None, start_token=None):
            calls.append((H, W, seed, start_token))
            return super().solve(H, W, seed=seed, start_token=start_token)

    monkeypatch.setitem(SOLVERS, DEFAULT_SOLVER, TrackingSolver)
    result = generate(
        library, build_compatibility(library, rule), tmp_path / mode,
        output=output, seed=0, max_attempts=1,
    )
    assert result.complete
    assert calls == [(2, 2, 0, None)]


def test_partial_results_and_seed_log(tmp_path, independent_library, monkeypatch):
    lib = independent_library
    table = build_compatibility(lib)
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
        generate(independent_library, build_compatibility(independent_library), run, solver_name="wfc", max_attempts=4)
    assert len(calls) == 1
    assert "implementation error" in (run / "generation_time_log.csv").read_text()


def test_script_returns_nonzero_on_exhaustion(tmp_path):
    source = tmp_path / "sample.png"
    Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8)).save(source)
    command = [sys.executable, str(ROOT / "scripts/run.py"), "generate", "--sample", str(source), "--patch-size", "2", "--output-size", "1", "2", "--max-attempts", "2", "--output-dir", str(tmp_path / "output")]
    result = subprocess.run(command, text=True, capture_output=True, timeout=30)
    assert result.returncode == 1, result.stderr
    assert "0/1 grids after 2 attempts" in result.stdout


@pytest.mark.parametrize("arguments", [["--patch-size", "2"], ["--augment-rot-reflect"], ["--periodic-input"]])
def test_mode_specific_flags_rejected(arguments, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["generate", "--patches", "missing.npz", "--output-dir", str(tmp_path), *arguments])
    assert exc.value.code == 2


def test_numpy_seed_budget_does_not_wrap(tmp_path, independent_library):
    with pytest.raises(ValueError, match="attempt budget"):
        generate(
            independent_library, build_compatibility(independent_library),
            tmp_path / "run", seed=np.int64(2**63 - 1), max_attempts=2,
        )
    assert not (tmp_path / "run").exists()


def test_random_seed_collisions_are_resampled(tmp_path, independent_library, monkeypatch):
    from wfc import load_grids

    values = iter([7, 7, 8])

    class RepeatingRNG:
        def integers(self, *args):
            return next(values)

    class SimpleSolver(WFCSolverEnhanced):
        def solve(self, H, W, seed=None, start_token=None):
            return np.zeros((H, W), dtype=int)

    monkeypatch.setattr(np.random, "default_rng", lambda *args: RepeatingRNG())
    monkeypatch.setitem(SOLVERS, DEFAULT_SOLVER, SimpleSolver)
    result = generate(independent_library, build_compatibility(independent_library),
                      tmp_path / "run", num_outputs=2, max_attempts=2)
    assert result.complete and result.attempts == 2
    _, seeds = load_grids(result.output_dir / "grids.npz", independent_library)
    assert seeds.tolist() == [7, 8]


@pytest.mark.parametrize("frequencies,use_original_weight,expected", [
    (None, False, "uniform"), ([5, 5, 5], False, "uniform"),
    ([1, 2, 4], False, "uniform"), (None, True, "from input"),
    ([5, 5, 5], True, "from input"), ([1, 2, 4], True, "from input"),
])
def test_generate_reports_selected_weights_and_unknown_augmentation(
    frequencies, use_original_weight, expected, tmp_path, capsys,
):
    library = PatternLibrary(np.arange(3, dtype=np.uint8).reshape(3, 1, 1, 1), frequencies)
    run = tmp_path / "run"
    generate(library, build_compatibility(library), run, seed=0, max_attempts=1,
             use_original_weight=use_original_weight)
    stdout = capsys.readouterr().out
    summary = (run / "generation_summary.txt").read_text()
    for text in (stdout, summary):
        assert f"Weights: {expected}\n" in text
        assert "Augmentation: unknown (not recorded in patches metadata)" in text


@pytest.mark.parametrize("source_kind", ["png", "squish"])
@pytest.mark.parametrize("augment", [False, True])
def test_cli_reports_augmentation_from_sample_and_saved_patches(
    source_kind, augment, tmp_path, capsys,
):
    from wfc import load_patches

    if source_kind == "png":
        source = tmp_path / "sample.png"
        Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(source)
        rule = "overlap"
    else:
        source = tmp_path / "sample.npz"
        np.savez(source, motif=np.zeros((4, 4), dtype=np.uint8),
                 widths=np.ones(4), heights=np.ones(4))
        rule = "range"
    options = ["--rule", rule, "--seed", "0", "--max-attempts", "1", "--grid-only"]
    args = ["generate", "--sample", str(source), *options,
            "--output-dir", str(tmp_path / "extracted")]
    if augment:
        args.append("--augment-rot-reflect")
    assert main(args) == 0
    first = capsys.readouterr().out
    patches = next((tmp_path / "extracted").rglob("patches.npz"))
    assert load_patches(patches).metadata["augmentation"] is augment
    # No augmentation flag on --patches: the recorded extraction state is reused.
    assert main(["generate", "--patches", str(patches), *options,
                 "--output-dir", str(tmp_path / "reused")]) == 0
    second = capsys.readouterr().out
    expected = "enabled" if augment else "disabled"
    for text in (first, second):
        assert "Weights: uniform" in text
        assert f"Augmentation: {expected}\n" in text
