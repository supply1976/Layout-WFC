"""Shared generation and output stages, saving each successful PNG immediately."""

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from .filters import CandidateFilter
from .outputs import OutputAdapter
from .solvers import DEFAULT_SOLVER, SOLVERS, ContradictionError, InitialContradictionError
from .validation import pair, positive_int, validate_grid_batch


@dataclass(frozen=True)
class GenerationResult:
    output_dir: Path
    successes: int
    requested: int
    attempts: int
    rejected: int = 0

    @property
    def complete(self):
        return self.successes == self.requested


class OutputError(RuntimeError):
    """An output stage failed; PNGs from earlier successful outputs remain available."""

    def __init__(self, stage, index, error):
        self.stage = stage
        self.index = index
        super().__init__(f"{stage} failed for output {index}: {error}")


def _output_grid(library, grid, seed, output_dir, output, show_plots, index, figures):
    def step(stage, operation):
        try:
            return operation()
        except Exception as exc:
            raise OutputError(stage, index, exc) from exc

    reconstructed = step("reconstruct", lambda: output.reconstruct(library, grid))
    decoded = step("decode", lambda: output.decode(reconstructed, library.metadata))
    # Save before optional display, and before the next solver attempt.
    step("export", lambda: output.export(decoded, seed, output_dir))
    figure = step("render", lambda: output.render(decoded, seed, output_dir, show_plots))
    if figure is not None:
        figures.append(figure)


def _finish_figures(figures, completed, show_plots):
    if figures:
        import matplotlib.pyplot as plt

        try:
            if completed and show_plots:
                plt.show()
        finally:
            for figure in figures:
                plt.close(figure)


def generate(
    library, compatibility, output_dir, *, output: OutputAdapter | None = None,
    solver_name=DEFAULT_SOLVER, output_size=(2, 2), num_outputs=1, seed=None,
    start_token=None, max_attempts=None, use_original_weight=False,
    candidate_filter: CandidateFilter | None = None, show_plots=False, report=print,
):
    """Generate and save PNGs; all status reporting goes to the supplied reporter.

    Omitted output uses the registered adapter for the compatibility rule.
    Contradictions after random choices retry; initial contradictions stop.
    Candidate rejections consume attempts without changing solver weights.
    """
    num_outputs = positive_int(num_outputs, "num_outputs")
    max_attempts = positive_int(
        1000 * num_outputs if max_attempts is None else max_attempts, "max_attempts",
    )
    H, W = pair(output_size, "output_size")
    compatibility.validate_library(library)
    if solver_name not in SOLVERS:
        raise ValueError(f"unknown solver {solver_name!r}")
    if not isinstance(use_original_weight, (bool, np.bool_)):
        raise ValueError("use_original_weight must be True or False")
    if output is None:
        from .modes import output_for

        output = output_for(library, compatibility.rule_name)
    frequencies = library.frequencies if use_original_weight else None
    solver = SOLVERS[solver_name](compatibility, frequencies)
    solver._validate_request(H, W, seed, start_token)
    seed = int(seed) if seed is not None else None
    if seed is not None and seed + max_attempts - 1 > np.iinfo(np.int64).max:
        raise ValueError("seed plus attempt budget must fit in a signed 64-bit integer")
    assess = candidate_filter.prepare(library, (H, W)) if candidate_filter is not None else None
    weight_mode = "from input" if use_original_weight else "uniform"
    augmentation = library.metadata.get("augmentation")
    augmentation_mode = (
        "enabled" if augmentation is True else "disabled" if augmentation is False
        else "unknown (not recorded in patches metadata)"
    )
    report(f"Solver: {solver_name}\nRule: {compatibility.rule_name}\nDecoder: {output.name}\n"
           f"Weights: {weight_mode}\nAugmentation: {augmentation_mode}")
    if candidate_filter is not None:
        report(f"Candidate filter: {candidate_filter.description}")
    if solver_name == "mrf":
        report("MRF applies weights to the first cell; subsequent choices are uniform.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng()
    used_seeds = set()
    figures = []
    successes = attempts = rejected = 0
    completed = False
    started = time.perf_counter()
    try:
        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            current_seed = seed + attempt - 1 if seed is not None else int(rng.integers(0, np.iinfo(np.int64).max))
            while current_seed in used_seeds:
                current_seed = int(rng.integers(0, np.iinfo(np.int64).max))
            used_seeds.add(current_seed)
            try:
                grid = solver.solve(H, W, seed=current_seed, start_token=start_token)
            except InitialContradictionError as exc:
                report(f"Stopped: {exc}")
                break
            except ContradictionError as exc:
                report(f"Contradiction on attempt {attempt}, seed={current_seed}: {exc}")
                continue
            compatibility.validate_grid(grid)
            if grid.shape != (H, W):
                raise ValueError("solver returned an unexpected grid shape")
            if assess is not None:
                assessment = assess(grid)
                if not assessment.accepted:
                    rejected += 1
                    report(f"Rejected attempt {attempt}, seed={current_seed}: {assessment.details}")
                    continue
            _output_grid(library, grid, current_seed, output_dir, output, show_plots, successes, figures)
            successes += 1
            selection = f"; {assessment.details}" if assess is not None else ""
            report(f"[{successes}/{num_outputs}] success on attempt {attempt}, seed={current_seed}{selection}")
            del grid
            if successes == num_outputs:
                break
        completed = True
    finally:
        _finish_figures(figures, completed, show_plots)
        report(f"Saved {successes}/{num_outputs} PNGs after {attempts} attempts to {output_dir}\n"
               f"Rejected candidates: {rejected}\nDuration: {time.perf_counter() - started:.3f} seconds")
    return GenerationResult(output_dir, successes, num_outputs, attempts, rejected)


def render_grids(library, grids, seeds, output_dir, *, output, show_plots=False):
    """Decode and save in-memory token grids through the same PNG output stages."""
    grids, seeds = validate_grid_batch(grids, seeds, library.K)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    completed = False
    try:
        for index, (grid, seed) in enumerate(zip(grids, seeds)):
            _output_grid(library, grid, int(seed), output_dir, output, show_plots, index, figures)
        completed = True
    finally:
        _finish_figures(figures, completed, show_plots)
    return output_dir
