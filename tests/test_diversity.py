"""Diversity selection must preserve complete patches and exact dimensions."""

import csv

import numpy as np
from PIL import Image
import pytest

from wfc import (
    CandidateAssessment, PatternLibrary, RangeDiversityFilter, RangeOutputAdapter,
    RangeRule, build_compatibility, generate, load_grids, save_patches,
)
from wfc.cli import main
from wfc.solvers import SOLVERS, WFCSolverEnhanced


@pytest.fixture(scope="module")
def complete_range():
    # All binary 3x3 neighborhoods, each with two different exact geometries.
    bits = (np.arange(512)[:, None] >> np.arange(8, -1, -1)) & 1
    patterns = np.ones((512, 3, 3, 3), dtype=np.int64)
    patterns[..., 0] = bits.reshape(512, 3, 3)
    patterns[:, [0, -1], :, 1] = 0
    patterns[:, :, [0, -1], 2] = 0
    alternative = patterns.copy()
    alternative[..., 1:] *= 2
    library = PatternLibrary(
        np.concatenate((patterns, alternative)), np.arange(1, 1025),
        metadata=dict(encoding="range", augmentation=False,
                      index_to_width={1: 10., 2: 20.}, index_to_height={1: 15., 2: 25.}),
    )
    return library, build_compatibility(library, RangeRule())


def grid_for(motif, dimension=1):
    padded = np.pad(motif, 1)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    codes = (windows.reshape(*motif.shape, 9) * (1 << np.arange(8, -1, -1))).sum(2)
    return codes + (dimension - 1) * 512


def test_counts_use_cropped_motif_and_correct_rectangular_axes(complete_range):
    library, table = complete_range
    motif = np.tile([0, 1, 0, 1, 0], (4, 1))
    grid = grid_for(motif)
    table.validate_grid(grid)
    assess = RangeDiversityFilter(2, 2).prepare(library, grid.shape)
    result = assess(grid)
    assert not result.accepted
    # The all-zero context border must not count as another physical row.
    assert "rows=1, columns=2" in result.details


def test_uniqueness_compares_motifs_not_dimension_ids_and_resets_per_run(complete_range):
    library, table = complete_range
    motif = np.eye(4, 5, dtype=np.uint8)
    config = RangeDiversityFilter(3, 3, unique_motifs=True)
    assess = config.prepare(library, motif.shape)
    for dimension in (1, 2):
        table.validate_grid(grid_for(motif, dimension))
    assert assess(grid_for(motif)).accepted
    result = assess(grid_for(motif, 2))
    assert not result.accepted and "duplicate" in result.details
    assert assess(grid_for(motif[::-1])).accepted
    assert config.prepare(library, motif.shape)(grid_for(motif)).accepted


def test_rejected_motifs_are_not_added_to_duplicate_history(complete_range):
    library, _ = complete_range
    assess = RangeDiversityFilter(2, 2, unique_motifs=True).prepare(library, (4, 5))
    for _ in range(2):
        result = assess(grid_for(np.zeros((4, 5), dtype=int)))
        assert not result.accepted and "below requested minimum" in result.details


@pytest.mark.parametrize("kwargs", [
    {"min_distinct_rows": 0}, {"min_distinct_cols": -1},
    {"min_distinct_rows": True}, {"min_distinct_cols": 1.5},
    {"unique_motifs": "True"},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        RangeDiversityFilter(**kwargs)


@pytest.mark.parametrize("shape,rows,cols", [((4, 5), 5, 1), ((4, 5), 1, 6), ((1, 5), 1, 3)])
def test_impossible_thresholds_fail_before_creating_run(complete_range, tmp_path, shape, rows, cols):
    library, table = complete_range
    with pytest.raises(ValueError, match="impossible"):
        generate(library, table, tmp_path / "run", output_size=shape,
                 candidate_filter=RangeDiversityFilter(rows, cols))
    assert not (tmp_path / "run").exists()


def test_rejections_retries_partial_results_and_exact_geometry(complete_range, tmp_path, monkeypatch):
    library, table = complete_range
    motif = np.eye(4, 5, dtype=np.uint8)
    candidates = [grid_for(np.zeros((4, 5), dtype=int)), grid_for(motif),
                  grid_for(motif, 2), grid_for(motif[::-1])]
    frequencies = []

    class Candidates(WFCSolverEnhanced):
        def solve(self, H, W, seed=None, start_token=None):
            frequencies.append(self.frequencies.copy())
            return candidates[seed].copy()

    monkeypatch.setitem(SOLVERS, "wfc_enhanced", Candidates)
    result = generate(library, table, tmp_path / "run", output_size=(4, 5),
                      num_outputs=3, seed=0, max_attempts=4,
                      candidate_filter=RangeDiversityFilter(3, 3, unique_motifs=True))
    assert not result.complete and result.successes == 2
    assert result.attempts == 4 and result.rejected == 2
    assert all(np.all(values == 1) for values in frequencies)
    grids, seeds = load_grids(result.output_dir / "grids.npz", library)
    assert seeds.tolist() == [1, 3]
    np.testing.assert_array_equal(grids, np.stack([candidates[1], candidates[3]]))
    adapter = RangeOutputAdapter()
    for grid in grids:
        table.validate_grid(grid)
        geometry = adapter.decode(adapter.reconstruct(library, grid), library.metadata)
        np.testing.assert_array_equal(geometry.widths, np.full(5, 10.))
        np.testing.assert_array_equal(geometry.heights, np.full(4, 15.))
    with (result.output_dir / "generation_time_log.csv").open() as log:
        rows = list(csv.DictReader(log))
    assert [row["status"] for row in rows] == ["rejected", "success", "rejected", "success"]
    assert "duplicate" in rows[2]["selection"]
    assert "rows=4, columns=5" in rows[1]["selection"]
    summary = (result.output_dir / "generation_summary.txt").read_text()
    assert "Rejected candidates: 2" in summary and "Weights: uniform" in summary
    assert "Candidate filter: squish motif:" in summary


@pytest.mark.parametrize("solver_name", list(SOLVERS))
@pytest.mark.parametrize("use_original_weight", [False, True])
def test_accept_all_filter_preserves_seeded_sampling(complete_range, tmp_path, solver_name, use_original_weight):
    library, table = complete_range
    options = dict(seed=0, max_attempts=1, solver_name=solver_name,
                   use_original_weight=use_original_weight)
    plain = generate(library, table, tmp_path / "plain", **options)
    filtered = generate(library, table, tmp_path / "filtered", **options,
                        candidate_filter=RangeDiversityFilter())
    assert plain.complete and filtered.complete and filtered.rejected == 0
    a, _ = load_grids(plain.output_dir / "grids.npz", library)
    b, _ = load_grids(filtered.output_dir / "grids.npz", library)
    np.testing.assert_array_equal(a, b)


def test_filter_errors_are_not_retried_and_preserve_previous_success(complete_range, tmp_path):
    library, table = complete_range

    class BrokenFilter:
        description = "test filter"

        def prepare(self, library, output_size):
            count = 0

            def assess(grid):
                nonlocal count
                count += 1
                if count > 1:
                    raise RuntimeError("filter failed")
                return CandidateAssessment(True, "accepted")

            return assess

    with pytest.raises(RuntimeError, match="filter failed"):
        generate(library, table, tmp_path / "run", num_outputs=3, seed=0,
                 max_attempts=5, candidate_filter=BrokenFilter())
    _, seeds = load_grids(tmp_path / "run/grids.npz", library)
    assert seeds.tolist() == [0]
    with (tmp_path / "run/generation_time_log.csv").open() as log:
        rows = list(csv.DictReader(log))
    assert [row["status"] for row in rows] == ["success", "error"]


def test_cli_filter_reuses_saved_patches_and_reports_exhaustion(tmp_path, capsys):
    from wfc import extract_sample

    source = tmp_path / "sample.npz"
    np.savez(source, motif=np.zeros((3, 3), dtype=np.uint8), heights=np.ones(3), widths=np.ones(3))
    library = extract_sample(source)
    patches = tmp_path / "patches.npz"
    save_patches(patches, library)
    for kind, path in (("--sample", source), ("--patches", patches)):
        destination = tmp_path / kind[2:]
        assert main(["generate", kind, str(path), "--rule", "range", "--grid-only",
                     "--output-size", "4", "5", "--unique-motifs", "--num-outputs", "2",
                     "--seed", "0", "--max-attempts", "3", "--output-dir", str(destination)]) == 1
        grids = next(destination.rglob("grids.npz"))
        _, seeds = load_grids(grids, library)
        assert seeds.tolist() == [0]
        assert "Rejected candidates: 2" in (grids.parent / "generation_summary.txt").read_text()
    assert "duplicate accepted motif" in capsys.readouterr().out


def test_cli_rejects_non_range_library(tmp_path, capsys):
    source = tmp_path / "sample.png"
    Image.fromarray(np.zeros((3, 3), dtype=np.uint8)).save(source)
    assert main(["generate", "--sample", str(source), "--unique-motifs",
                 "--output-dir", str(tmp_path / "run")]) == 2
    assert "require squish/range patches" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--min-distinct-rows", "--min-distinct-cols"])
def test_cli_rejects_nonpositive_thresholds(flag, tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["generate", "--sample", "missing.npz", flag, "0", "--output-dir", str(tmp_path)])
    assert error.value.code == 2
