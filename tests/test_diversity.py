"""Diversity selection must preserve complete patches and exact dimensions."""


import numpy as np
from PIL import Image
import pytest

from wfc import (
    CandidateAssessment, PatternLibrary, SquishDiversityFilter,
    SquishWildcardRule, build_compatibility, generate, load_squish, load_png,
)
from wfc.cli import main
from conftest import write_squish
from wfc.solvers import SOLVERS, WFCSolverEnhanced


@pytest.fixture(scope="module")
def complete_squish():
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
        metadata=dict(encoding="squish-geometry", augmentation=False,
                      index_to_width={1: 10., 2: 20.}, index_to_height={1: 15., 2: 25.}),
    )
    return library, build_compatibility(library, SquishWildcardRule())


def grid_for(motif, dimension=1):
    padded = np.pad(motif, 1)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    codes = (windows.reshape(*motif.shape, 9) * (1 << np.arange(8, -1, -1))).sum(2)
    return codes + (dimension - 1) * 512


def test_counts_use_cropped_motif_and_correct_rectangular_axes(complete_squish):
    library, table = complete_squish
    motif = np.tile([0, 1, 0, 1, 0], (4, 1))
    grid = grid_for(motif)
    table.validate_grid(grid)
    assess = SquishDiversityFilter(2, 2).prepare(library, grid.shape)
    result = assess(grid)
    assert not result.accepted
    # The all-zero context border must not count as another physical row.
    assert "rows=1, columns=2" in result.details


def test_uniqueness_compares_motifs_not_dimension_ids_and_resets_per_run(complete_squish):
    library, table = complete_squish
    motif = np.eye(4, 5, dtype=np.uint8)
    config = SquishDiversityFilter(3, 3, unique_motifs=True)
    assess = config.prepare(library, motif.shape)
    for dimension in (1, 2):
        table.validate_grid(grid_for(motif, dimension))
    assert assess(grid_for(motif)).accepted
    result = assess(grid_for(motif, 2))
    assert not result.accepted and "duplicate" in result.details
    assert assess(grid_for(motif[::-1])).accepted
    assert config.prepare(library, motif.shape)(grid_for(motif)).accepted


def test_rejected_motifs_are_not_added_to_duplicate_history(complete_squish):
    library, _ = complete_squish
    assess = SquishDiversityFilter(2, 2, unique_motifs=True).prepare(library, (4, 5))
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
        SquishDiversityFilter(**kwargs)


@pytest.mark.parametrize("shape,rows,cols", [((4, 5), 5, 1), ((4, 5), 1, 6), ((1, 5), 1, 3)])
def test_impossible_thresholds_fail_before_creating_run(complete_squish, tmp_path, shape, rows, cols):
    library, table = complete_squish
    with pytest.raises(ValueError, match="impossible"):
        generate(library, table, tmp_path / "run", output_size=shape,
                 candidate_filter=SquishDiversityFilter(rows, cols))
    assert not (tmp_path / "run").exists()


def test_rejections_retries_partial_results_and_exact_geometry(complete_squish, tmp_path, monkeypatch):
    library, table = complete_squish
    motif = np.eye(4, 5, dtype=np.uint8)
    candidates = [grid_for(np.zeros((4, 5), dtype=int)), grid_for(motif),
                  grid_for(motif, 2), grid_for(motif[::-1])]
    frequencies = []

    class Candidates(WFCSolverEnhanced):
        def solve(self, H, W, seed=None, start_token=None):
            frequencies.append(self.frequencies.copy())
            return candidates[seed].copy()

    monkeypatch.setitem(SOLVERS, "wfc_enhanced", Candidates)
    messages = []
    result = generate(library, table, tmp_path / "run", output_size=(4, 5), report=messages.append,
                      num_outputs=3, seed=0, max_attempts=4,
                      candidate_filter=SquishDiversityFilter(3, 3, unique_motifs=True))
    assert not result.complete and result.successes == 2
    assert result.attempts == 4 and result.rejected == 2
    assert all(np.all(values == 1) for values in frequencies)
    paths = sorted(result.output_dir.rglob("*.png"))
    assert [p.name for p in paths] == ["image_seed1.png", "image_seed3.png"]
    for path, expected in zip(paths, (motif, motif[::-1])):
        geometry = load_squish(path)
        np.testing.assert_array_equal(geometry.motif[1:-1, 1:-1], expected)
        np.testing.assert_array_equal(geometry.widths, [0, 10, 10, 10, 10, 10, 0])
        np.testing.assert_array_equal(geometry.heights, [0, 15, 15, 15, 15, 0])
    text = "\n".join(messages)
    assert "duplicate" in text and "rows=4, columns=5" in text
    assert "Rejected candidates: 2" in text and "Weights: uniform" in text


@pytest.mark.parametrize("solver_name", list(SOLVERS))
@pytest.mark.parametrize("use_original_weight", [False, True])
def test_accept_all_filter_preserves_seeded_sampling(complete_squish, tmp_path, solver_name, use_original_weight):
    library, table = complete_squish
    options = dict(seed=0, max_attempts=1, solver_name=solver_name,
                   use_original_weight=use_original_weight)
    plain = generate(library, table, tmp_path / "plain", **options)
    filtered = generate(library, table, tmp_path / "filtered", **options,
                        candidate_filter=SquishDiversityFilter())
    assert plain.complete and filtered.complete and filtered.rejected == 0
    a = load_png(next(plain.output_dir.rglob("*.png")))
    b = load_png(next(filtered.output_dir.rglob("*.png")))
    np.testing.assert_array_equal(a, b)


def test_filter_errors_are_not_retried_and_preserve_previous_success(complete_squish, tmp_path):
    library, table = complete_squish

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
    assert [p.name for p in (tmp_path / "run").rglob("*.png")] == ["image_seed0.png"]


def test_cli_filter_reports_exhaustion(tmp_path, capsys):
    source = write_squish(tmp_path / "sample.png", np.zeros((3, 3)))
    destination = tmp_path / "out"
    assert main(["generate", "--sample", str(source), "--rule", "squish-wildcard",
                 "--output-size", "4", "5", "--unique-motifs", "--num-outputs", "2",
                 "--seed", "0", "--max-attempts", "3", "--output-dir", str(destination)]) == 1
    assert [p.name for p in destination.rglob("*.png")] == ["image_seed0.png"]
    text = capsys.readouterr().out
    assert "duplicate accepted motif" in text and "Rejected candidates: 2" in text


def test_cli_rejects_non_squish_library(tmp_path, capsys):
    source = tmp_path / "sample.png"
    Image.fromarray(np.zeros((3, 3), dtype=np.uint8)).save(source)
    assert main(["generate", "--sample", str(source), "--unique-motifs",
                 "--output-dir", str(tmp_path / "run")]) == 2
    assert "require --rule squish-wildcard" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--min-distinct-rows", "--min-distinct-cols"])
def test_cli_rejects_nonpositive_thresholds(flag, tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["generate", "--sample", "missing.png", flag, "0", "--output-dir", str(tmp_path)])
    assert error.value.code == 2
