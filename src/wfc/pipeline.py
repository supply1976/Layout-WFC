"""Generate token grids first; reconstruct, decode, and render them independently."""

import csv
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from .outputs import OutputAdapter
from .filters import CandidateFilter
from .solvers import DEFAULT_SOLVER, SOLVERS, ContradictionError, InitialContradictionError
from .sources import load_grids, save_grids, save_input_grid, save_patches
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
    """An output stage failed after token generation; saved grids can be rendered again."""

    def __init__(self, stage, index, error):
        self.stage = stage
        self.index = index
        super().__init__(f"{stage} failed for output {index}: {error}")


def generate(
    library, compatibility, output_dir, *, output: OutputAdapter | None = None,
    solver_name=DEFAULT_SOLVER, output_size=(2, 2), num_outputs=1, seed=None,
    start_token=None, max_attempts=None, use_original_weight=False,
    candidate_filter: CandidateFilter | None = None, show_plots=False, report=print,
):
    """Save library-bound grids, optionally followed by explicit output stages.

    Python callers supply an output adapter to visualize results; output=None
    produces only reusable numeric artifacts. Contradictions after random
    choices retry; contradictions during initialization stop immediately.
    Weights are uniform unless use_original_weight=True; saved patches always
    retain their original frequencies.
    An optional candidate filter rejects complete grids without changing the
    library, compatibility table, or solver weights. Rejections consume attempts.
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
    settings = f"Weights: {weight_mode}\nAugmentation: {augmentation_mode}"
    if candidate_filter is not None:
        settings += f"\nCandidate filter: {candidate_filter.description}"
    report(settings)
    if solver_name == "mrf":
        report("MRF applies weights to the first cell; subsequent choices are uniform.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    save_patches(output_dir / "patches.npz", library)
    compatibility.save(output_dir / "compatibility.npz")
    if library.source_grid is not None:
        save_input_grid(output_dir / "input_grid.txt", library)
        report(f"Input token grid: {library.source_grid.shape} saved to {output_dir / 'input_grid.txt'}")
    else:
        report("Input token grid unavailable: patches have no original input positions; extract the sample again.")
    rng = np.random.default_rng()
    used_seeds = set()
    grids, seeds = [], []
    attempts, duration = 0, 0.0
    rejected = 0
    stop_reason = None
    fields = ["output_index", "attempt", "seed", "duration_sec", "status", "error"]
    if assess is not None:
        fields.append("selection")
    try:
        with (output_dir / "generation_time_log.csv").open("w", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=fields)
            writer.writeheader()
            for attempt in range(1, max_attempts + 1):
                attempts = attempt
                current_seed = (
                    seed + attempt - 1 if seed is not None
                    else int(rng.integers(0, np.iinfo(np.int64).max))
                )
                while current_seed in used_seeds:
                    current_seed = int(rng.integers(0, np.iinfo(np.int64).max))
                used_seeds.add(current_seed)
                started = time.perf_counter()
                row = dict(
                    output_index=len(grids), attempt=attempt, seed=current_seed,
                    status="success", error="",
                )
                try:
                    grid = solver.solve(H, W, seed=current_seed, start_token=start_token)
                    compatibility.validate_grid(grid)
                    if grid.shape != (H, W):
                        raise ValueError("solver returned an unexpected grid shape")
                    if assess is not None:
                        assessment = assess(grid)
                        row["selection"] = assessment.details
                        if not assessment.accepted:
                            row["status"] = "rejected"
                            rejected += 1
                    if row["status"] == "success":
                        grids.append(grid)
                        seeds.append(current_seed)
                except ContradictionError as exc:
                    row.update(status="contradiction", error=str(exc))
                    if isinstance(exc, InitialContradictionError):
                        stop_reason = str(exc)
                        report(f"Stopped: {stop_reason}")
                        break
                except Exception as exc:
                    row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    raise
                finally:
                    row["duration_sec"] = time.perf_counter() - started
                    duration += row["duration_sec"]
                    writer.writerow(row)
                    log.flush()
                if row["status"] == "success":
                    selection = f"; {row['selection']}" if assess is not None else ""
                    report(
                        f"[{len(grids)}/{num_outputs}] success on attempt {attempt}, "
                        f"seed={current_seed}{selection}",
                    )
                elif row["status"] == "rejected":
                    report(f"Rejected attempt {attempt}, seed={current_seed}: {row['selection']}")
                if len(grids) == num_outputs:
                    break
    finally:
        # Persist successes before any reconstruction, decoding, or plotting.
        if grids:
            save_grids(output_dir / "grids.npz", grids, seeds, library)
        rate = len(grids) / attempts if attempts else 0.0
        summary = (
            f"Total attempts: {attempts}\nSuccesses: {len(grids)}/{num_outputs}\n"
            f"Success rate: {rate:.4f}\nDuration: {duration:.3f} seconds\n"
            f"Solver: {solver_name}\nRule: {compatibility.rule_name}\n"
            f"Decoder: {output.name if output is not None else 'grid-only'}\n"
            f"{settings}\n"
        )
        if stop_reason is not None:
            summary += f"Stopped: {stop_reason}\n"
        if assess is not None:
            summary += f"Rejected candidates: {rejected}\n"
        (output_dir / "generation_summary.txt").write_text(summary)
    report(f"Saved {len(grids)}/{num_outputs} grids after {attempts} attempts to {output_dir}")
    if output is not None and grids:
        render_grids(library, grids, seeds, output_dir, output=output, show_plots=show_plots)
    return GenerationResult(output_dir, len(grids), num_outputs, attempts, rejected)


def render_grids(library, grids, seeds, output_dir, *, output, show_plots=False):
    """Run explicit output stages on supplied arrays, without creating a solver."""
    grids, seeds = validate_grid_batch(grids, seeds, library.K)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    completed = False
    try:
        with (output_dir / "render_log.csv").open("w", newline="") as log:
            writer = csv.DictWriter(
                log, fieldnames=["output_index", "seed", "stage", "duration_sec", "status", "error"],
            )
            writer.writeheader()

            def step(stage, index, seed, operation):
                started = time.perf_counter()
                row = dict(output_index=index, seed=seed, stage=stage, status="success", error="")
                try:
                    return operation()
                except Exception as exc:
                    row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    raise OutputError(stage, index, exc) from exc
                finally:
                    row["duration_sec"] = time.perf_counter() - started
                    writer.writerow(row)
                    log.flush()

            for index, (grid, seed) in enumerate(zip(grids, seeds)):
                reconstructed = step(
                    "reconstruct", index, seed, lambda: output.reconstruct(library, grid),
                )
                decoded = step(
                    "decode", index, seed, lambda: output.decode(reconstructed, library.metadata),
                )
                figure = step(
                    "render", index, seed,
                    lambda: output.render(decoded, int(seed), output_dir, show_plots),
                )
                if figure is not None:
                    figures.append(figure)
                step(
                    "export", index, seed,
                    lambda: output.export(decoded, int(seed), output_dir),
                )
                # Release arrays before reconstructing the next output. Interactive
                # figures are deliberately kept until plt.show() at the end.
                del reconstructed, decoded, figure
            completed = True
    finally:
        if figures:
            import matplotlib.pyplot as plt

            try:
                if show_plots and completed:
                    plt.show()
            finally:
                for figure in figures:
                    plt.close(figure)
    return output_dir


def render_saved_grids(grids_path, library, output_dir, *, output, show_plots=False):
    """Check the saved library binding before reconstructing a saved grid batch."""
    grids, seeds = load_grids(grids_path, library)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    return render_grids(library, grids, seeds, output_dir, output=output, show_plots=show_plots)
