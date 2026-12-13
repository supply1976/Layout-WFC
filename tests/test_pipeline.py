import csv

import numpy as np
from PIL import Image
import pytest
from scipy import sparse

from wfc import (
    build_compatibility, CompatibilityTable, ContradictionError, InitialContradictionError,
    PatternLibrary, WFCSolverEnhanced,
)
from wfc.cli import main
from wfc.pipeline import generate
from wfc.solvers import DEFAULT_SOLVER, SOLVERS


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


def test_generate_uses_enhanced_solver_by_default(
    tmp_path, independent_library, monkeypatch,
):
    assert DEFAULT_SOLVER == "wfc_enhanced"
    assert SOLVERS[DEFAULT_SOLVER] is WFCSolverEnhanced
    library = independent_library
    calls = []

    class TrackingSolver(WFCSolverEnhanced):
        def solve(self, H, W, seed=None, start_token=None):
            calls.append((H, W, seed, start_token))
            return super().solve(H, W, seed=seed, start_token=start_token)

    monkeypatch.setitem(SOLVERS, DEFAULT_SOLVER, TrackingSolver)
    result = generate(
        library, build_compatibility(library), tmp_path / "run", seed=0, max_attempts=1,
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


def test_cli_process_stops_on_initial_contradiction(tmp_path, cli_process):
    source = tmp_path / "sample.png"
    Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8)).save(source)
    result = cli_process("generate", "--sample", source, "--patch-size", "2",
                         "--output-size", "1", "2", "--max-attempts", "2",
                         "--output-dir", tmp_path / "output")
    assert result.returncode == 1, result.stderr
    assert "0/1 grids after 1 attempts" in result.stdout
    assert "changing the seed cannot help" in result.stdout
    run = next((tmp_path / "output").glob("generate_*"))
    assert "Stopped: constraints are inconsistent" in (run / "generation_summary.txt").read_text()
    with (run / "generation_time_log.csv").open() as log:
        rows = list(csv.DictReader(log))
    assert len(rows) == 1 and rows[0]["status"] == "contradiction"
    assert not (run / "grids.npz").exists()
    np.testing.assert_array_equal(np.loadtxt(run / "input_grid.txt", dtype=int, ndmin=2), [[0]])


@pytest.mark.parametrize("arguments", [["--patch-size", "2"], ["--augment-rot-reflect"], ["--periodic-input"]])
def test_extraction_flags_require_a_sample(arguments, tmp_path):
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
    reused_patches = next((tmp_path / "reused").rglob("patches.npz"))
    for path in (patches, reused_patches):
        np.testing.assert_array_equal(
            np.loadtxt(path.parent / "input_grid.txt", dtype=int, ndmin=2),
            load_patches(patches).source_grid,
        )
    assert (patches.parent / "input_grid.txt").read_text() == (reused_patches.parent / "input_grid.txt").read_text()
    expected = "enabled" if augment else "disabled"
    for text in (first, second):
        assert "Weights: uniform" in text
        assert f"Augmentation: {expected}\n" in text


def noncommuting_table():
    # Every token has support in each direction, so initial arc consistency
    # passes. The two permutations disagree around a square for every token:
    # pinning any cell exposes the contradiction.
    library = PatternLibrary(np.arange(3).reshape(3, 1, 1, 1))
    up = sparse.csr_matrix(np.eye(3, dtype=bool)[[0, 2, 1]])
    right = sparse.csr_matrix(np.eye(3, dtype=bool)[[1, 0, 2]])
    return library, CompatibilityTable((up, right, up.T, right.T), library.fingerprint)


@pytest.mark.parametrize("solver_name", ["wfc", "wfc_enhanced", "wfc_enhanced2"])
@pytest.mark.parametrize("cause", ["initial_domains", "fixed_start"])
def test_initial_contradictions_stop_after_one_attempt(solver_name, cause, tmp_path):
    library, table = noncommuting_table()
    start_token = 0 if cause == "fixed_start" else None
    if cause == "initial_domains":
        matrix = sparse.csr_matrix((library.K, library.K), dtype=bool)
        table = CompatibilityTable((matrix,) * 4, library.fingerprint)
    solver = SOLVERS[solver_name](table)
    for seed in (0, 1):
        with pytest.raises(InitialContradictionError, match="changing the seed cannot help"):
            solver.solve(2, 2, seed=seed, start_token=start_token)

    messages = []
    result = generate(
        library, table, tmp_path / "run", solver_name=solver_name,
        seed=0, start_token=start_token, max_attempts=20, report=messages.append,
    )
    assert not result.complete and result.attempts == 1
    assert result.successes == 0
    assert any("Stopped:" in message for message in messages)
    assert "Stopped:" in (result.output_dir / "generation_summary.txt").read_text()
    with (result.output_dir / "generation_time_log.csv").open() as log:
        rows = list(csv.DictReader(log))
    assert len(rows) == 1 and rows[0]["status"] == "contradiction"


@pytest.mark.parametrize("solver_name", ["wfc", "wfc_enhanced", "wfc_enhanced2"])
def test_contradictions_after_random_choices_still_retry(solver_name, tmp_path):
    library, table = noncommuting_table()
    with pytest.raises(ContradictionError) as error:
        SOLVERS[solver_name](table).solve(2, 2, seed=0)
    assert not isinstance(error.value, InitialContradictionError)

    result = generate(library, table, tmp_path / "run", solver_name=solver_name,
                      seed=0, max_attempts=3)
    assert not result.complete and result.attempts == 3
    assert "Stopped:" not in (result.output_dir / "generation_summary.txt").read_text()
    with (result.output_dir / "generation_time_log.csv").open() as log:
        rows = list(csv.DictReader(log))
    assert [int(row["seed"]) for row in rows] == [0, 1, 2]
    assert all(row["status"] == "contradiction" for row in rows)


@pytest.mark.parametrize("scenario,attempts,successful_seed", [
    ("success", 1, 0), ("initial_contradiction", 1, None), ("random_contradiction", 2, 1),
])
def test_benchmark_uses_uniform_weights_and_correct_retry_policy(
    scenario, attempts, successful_seed, tmp_path, monkeypatch,
):
    import runpy
    from types import SimpleNamespace
    from conftest import ROOT

    path = tmp_path / "sample.npz"
    # Two occurrences of a single patch distinguish input weight 2 from uniform 1.
    np.savez(path, motif=np.zeros((3, 4), dtype=np.uint8),
             widths=np.ones(4), heights=np.ones(3))
    calls = []

    class BenchmarkSolver(WFCSolverEnhanced):
        def solve(self, H, W, seed=None, start_token=None):
            np.testing.assert_array_equal(self.frequencies, [1.])
            calls.append(seed)
            if scenario == "initial_contradiction":
                raise InitialContradictionError("fixed contradiction")
            if scenario == "random_contradiction" and seed == 0:
                raise ContradictionError("random dead end")
            return super().solve(H, W, seed=seed, start_token=start_token)

    monkeypatch.setitem(SOLVERS, "wfc_enhanced", BenchmarkSolver)
    worker = runpy.run_path(str(ROOT / "scripts/benchmark_wfc.py"))["worker"]
    result = worker(SimpleNamespace(sample=path, patch_size=3, worker="wfc_enhanced",
                                    sizes=[2], max_attempts=20))
    assert result["weights"] == "uniform"
    assert calls == list(range(attempts))
    assert result["attempts"] == attempts
    assert result["successful_seed"] == successful_seed
    assert result["contradictions"] == attempts - (successful_seed is not None)
    assert result["stop_reason"] == ("fixed contradiction" if scenario == "initial_contradiction" else None)
