"""Generation persists token grids before independently recoverable output stages."""

import csv
from dataclasses import replace

import numpy as np
from PIL import Image
import pytest
from scipy import sparse

from wfc import (
    OutputError, PatternLibrary, PixelOutputAdapter, RangeOutputAdapter, RangeRule,
    WFCSolverEnhanced, build_compatibility, generate, load_grids, load_patches,
    render_saved_grids, save_grids, save_patches, load_squish,
)
from wfc.cli import main
from wfc.solvers import SOLVERS
from conftest import encode


def constant_range_library(metadata=True):
    return PatternLibrary(
        encode(np.ones((3, 3)), [1], [2])[None], metadata={
            "encoding": "range", **({
                "index_to_height": {1: 15}, "index_to_width": {2: 12},
            } if metadata else {}),
        },
    )


@pytest.mark.parametrize("encoding", ["pixels", "range"])
def test_separate_render_matches_generation_for_whole_batch(encoding, tmp_path, monkeypatch):
    if encoding == "pixels":
        library = PatternLibrary(np.array([0, 255], dtype=np.uint8).reshape(2, 1, 1, 1),
                                 [1, 2], metadata={"encoding": "pixels"})
        output, rule, subdir = PixelOutputAdapter(), None, "images"
    else:
        library = constant_range_library()
        output, rule, subdir = RangeOutputAdapter(), RangeRule(), "pattern_images"
    table = build_compatibility(library, rule)
    run = tmp_path / "generate"
    generate(library, table, run, output=output, num_outputs=2, seed=0, max_attempts=2)
    loaded = load_patches(run / "patches.npz")
    grids, seeds = load_grids(run / "grids.npz", loaded)

    def forbidden_solver(*args, **kwargs):
        raise AssertionError("render must not construct a solver")

    for name in SOLVERS:
        monkeypatch.setitem(SOLVERS, name, forbidden_solver)
    # Rendering needs patches and grids only, even if the compatibility cache is absent.
    (run / "compatibility.npz").unlink()
    assert main(["render", "--grids", str(run / "grids.npz"), "--patches", str(run / "patches.npz"),
                 "--output-dir", str(tmp_path / "rendered")]) == 0
    rendered = next((tmp_path / "rendered").iterdir())
    assert len(list((rendered / subdir).glob("*.png"))) == 2
    for original in (run / subdir).glob("*.png"):
        with Image.open(original) as a, Image.open(rendered / subdir / original.name) as b:
            np.testing.assert_array_equal(np.array(a), np.array(b))
    if encoding == "range":
        for i, (grid, seed) in enumerate(zip(grids, seeds)):
            name = f"squish_patterns/pattern_seed{seed}.npz"
            a, b = load_squish(run / name), load_squish(rendered / name)
            expected = output.decode(output.reconstruct(library, grid), library.metadata)
            np.testing.assert_array_equal(a.motif, b.motif)
            np.testing.assert_array_equal(b.heights, expected.heights)
            np.testing.assert_array_equal(b.widths, expected.widths)
            assert b.to_bbox_list() == expected.to_bbox_list()


def test_missing_range_dimensions_fail_only_at_decode_and_can_be_recovered(tmp_path):
    library = constant_range_library(metadata=False)
    table = build_compatibility(library, RangeRule())
    # Rule construction and the solver do not need physical dimensions.
    table.validate_grid(WFCSolverEnhanced(table).solve(3, 4))
    run = tmp_path / "generation"
    with pytest.raises(OutputError, match="decode failed.*index_to_height") as error:
        generate(library, table, run, output=RangeOutputAdapter(),
                 num_outputs=2, seed=0, max_attempts=3)
    assert error.value.stage == "decode"
    loaded = load_patches(run / "patches.npz")
    grids, seeds = load_grids(run / "grids.npz", loaded)
    assert len(grids) == len(seeds) == 2
    with (run / "generation_time_log.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [row["status"] for row in rows] == ["success", "success"]
    with (run / "render_log.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [row["stage"] for row in rows] == ["reconstruct", "decode"]
    assert rows[-1]["status"] == "error"
    fixed = replace(loaded, metadata=constant_range_library().metadata)
    rendered = render_saved_grids(run / "grids.npz", fixed, tmp_path / "recovered", output=RangeOutputAdapter())
    assert len(list(rendered.rglob("pattern_seed*.png"))) == 2


@pytest.mark.parametrize("stage", ["reconstruct", "decode", "render", "export"])
def test_output_failure_does_not_retry_solver_or_lose_grids(stage, tmp_path, independent_library):
    class FailingOutput(PixelOutputAdapter):
        pass

    def fail(*args, **kwargs):
        raise OSError("forced output failure")

    setattr(FailingOutput, stage, fail)
    run = tmp_path / "run"
    with pytest.raises(OutputError, match=f"{stage} failed"):
        generate(independent_library, build_compatibility(independent_library), run,
                 output=FailingOutput(), seed=0, max_attempts=5)
    grids, seeds = load_grids(run / "grids.npz", load_patches(run / "patches.npz"))
    assert len(grids) == 1 and seeds.tolist() == [0]
    with (run / "generation_time_log.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1 and rows[0]["status"] == "success"
    assert "Total attempts: 1\n" in (run / "generation_summary.txt").read_text()
    assert "forced output failure" in (run / "render_log.csv").read_text()


def test_grid_only_cli_skips_dimension_decoding_and_uses_cached_rule(tmp_path):
    library = constant_range_library(metadata=False)
    source = tmp_path / "patches.npz"
    save_patches(source, library)
    args = ["generate", "--patches", str(source), "--grid-only", "--seed", "0", "--max-attempts", "1"]
    # Pre-extracted patches default to exact overlap unless a rule is selected.
    # Its context dimensions conflict under exact overlap for this multi-cell grid.
    assert main([*args, "--output-dir", str(tmp_path / "default")]) == 1
    summary = next((tmp_path / "default").rglob("generation_summary.txt")).read_text()
    assert "Rule: overlap\n" in summary
    assert main([*args, "--rule", "range", "--output-dir", str(tmp_path / "first")]) == 0
    run = next((tmp_path / "first").iterdir())
    assert not (run / "render_log.csv").exists()
    assert not list(run.rglob("*.png"))
    cache = str(run / "compatibility.npz")
    assert main([*args, "--compatibility", cache, "--output-dir", str(tmp_path / "cached")]) == 0
    summary = next((tmp_path / "cached").rglob("generation_summary.txt")).read_text()
    assert "Rule: range\n" in summary
    assert main([*args, "--compatibility", cache, "--rule", "overlap", "--output-dir", str(tmp_path / "bad")]) == 2
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("metadata", [{}, {"encoding": "custom"}, {"encoding": {"invalid": "type"}}])
def test_unknown_encoding_requires_explicit_decoder_or_grid_only(tmp_path, independent_library, metadata):
    source = tmp_path / "unknown.npz"
    save_patches(source, replace(independent_library, metadata=metadata))
    args = ["generate", "--patches", str(source), "--seed", "0", "--max-attempts", "1"]
    assert main([*args, "--output-dir", str(tmp_path / "auto")]) == 2
    assert not (tmp_path / "auto").exists()
    assert main([*args, "--decoder", "pixels", "--output-dir", str(tmp_path / "explicit")]) == 0
    assert main([*args, "--grid-only", "--output-dir", str(tmp_path / "grids")]) == 0


def test_render_rejects_mismatched_library_before_writing(tmp_path, independent_library):
    path = tmp_path / "grids.npz"
    save_grids(path, [[[0, 1]]], [0], independent_library)
    wrong = replace(independent_library, patterns=independent_library.patterns[::-1])
    with pytest.raises(ValueError, match="ordered patches/layout"):
        render_saved_grids(path, wrong, tmp_path / "rendered", output=PixelOutputAdapter())
    assert not (tmp_path / "rendered").exists()


def test_custom_rule_integrates_without_new_solver_or_source(tmp_path, independent_library):
    class AlternatingRule:
        name = "alternating"
        version = 1
        parameters = {"allow_self": False}

        def build(self, library):
            return (sparse.csr_matrix(~np.eye(library.K, dtype=bool)),) * 4

    result = generate(independent_library, build_compatibility(independent_library, AlternatingRule()),
                      tmp_path / "custom", seed=0, max_attempts=1)
    assert result.complete
    grids, _ = load_grids(result.output_dir / "grids.npz", independent_library)
    assert np.all(grids[:, :, 1:] != grids[:, :, :-1])
    assert np.all(grids[:, 1:, :] != grids[:, :-1, :])


@pytest.mark.parametrize("encoding", ["pixels", "range"])
def test_duplicate_seeds_rejected_before_saving_or_rendering(encoding, tmp_path, independent_library):
    from conftest import range_library
    from wfc import render_grids

    library = independent_library if encoding == "pixels" else range_library()
    output = PixelOutputAdapter() if encoding == "pixels" else RangeOutputAdapter()
    grids = np.array([[[0]], [[1]]])
    path = tmp_path / "grids.npz"
    with pytest.raises(ValueError, match="seeds must be unique"):
        save_grids(path, grids, [7, 7], library)
    assert not path.exists()
    with pytest.raises(ValueError, match="seeds must be unique"):
        render_grids(library, grids, [7, 7], tmp_path / "direct", output=output)
    assert not (tmp_path / "direct").exists()

    # A conflicting batch may also come from an externally written archive.
    save_grids(path, grids, [7, 8], library)
    with np.load(path, allow_pickle=False) as archive:
        payload = dict(archive)
    payload["seeds"] = np.array([7, 7])
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="seeds must be unique"):
        render_saved_grids(path, library, tmp_path / "saved", output=output)
    assert not (tmp_path / "saved").exists()


@pytest.mark.parametrize("encoding", ["pixels", "range"])
def test_outputs_are_exported_and_released_before_next_reconstruction(encoding, tmp_path):
    import weakref
    from wfc import render_grids

    library = (PatternLibrary(np.zeros((1, 128, 128, 3), dtype=np.uint8))
               if encoding == "pixels" else constant_range_library())
    parent = PixelOutputAdapter if encoding == "pixels" else RangeOutputAdapter
    buffers, decoded_objects, exported = [], [], []

    class TrackingOutput(parent):
        def reconstruct(self, library, grid):
            assert len(exported) == len(buffers)
            assert all(ref() is None for ref in buffers + decoded_objects)
            reconstructed = super().reconstruct(library, grid)
            buffers.append(weakref.ref(reconstructed))
            return reconstructed

        def decode(self, reconstructed, metadata):
            decoded = super().decode(reconstructed, metadata)
            decoded_objects.append(weakref.ref(decoded))
            return decoded

        def export(self, decoded, seed, directory):
            super().export(decoded, seed, directory)
            exported.append(seed)

    render_grids(library, np.zeros((4, 1, 1), dtype=int), np.arange(4),
                 tmp_path, output=TrackingOutput())
    assert exported == [0, 1, 2, 3]
    assert all(ref() is None for ref in buffers + decoded_objects)
    subdir = "images" if encoding == "pixels" else "squish_patterns"
    assert len(list((tmp_path / subdir).iterdir())) == 4


def test_later_render_failure_preserves_already_exported_geometry(tmp_path):
    library = constant_range_library()

    class FailSecondRender(RangeOutputAdapter):
        def render(self, decoded, seed, directory, show_plots=False):
            if seed == 1:
                raise OSError("second output failed")
            return super().render(decoded, seed, directory, show_plots)

    run = tmp_path / "run"
    with pytest.raises(OutputError, match="render failed for output 1"):
        generate(library, build_compatibility(library, RangeRule()), run,
                 output=FailSecondRender(), num_outputs=2, seed=0, max_attempts=2)
    assert load_squish(run / "squish_patterns/pattern_seed0.npz").motif.shape == (2, 2)
    assert not (run / "squish_patterns/pattern_seed1.npz").exists()
    grids, seeds = load_grids(run / "grids.npz", library)
    assert len(grids) == 2 and seeds.tolist() == [0, 1]
