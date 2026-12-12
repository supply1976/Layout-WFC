"""Bounded generation, artifact persistence, and attempt reporting."""

import csv
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from .base import ContradictionError
from .mrf_solver import MRFSolver
from .patterns import pair, positive_int
from .renderer import PNGRenderer, RangePatternRenderer
from .wfc_solver import WFCSolver
from .wfc_solver_enhance import WFCSolverEnhanced
from .wfc_solver_enhance2 import WFCSolverEnhanced2

SOLVERS = {
    "wfc": WFCSolver,
    "wfc_enhanced": WFCSolverEnhanced,
    "wfc_enhanced2": WFCSolverEnhanced2,
    "mrf": MRFSolver,
}


@dataclass(frozen=True)
class GenerationResult:
    output_dir: Path
    successes: int
    requested: int
    attempts: int

    @property
    def complete(self):
        return self.successes == self.requested


def generate(
    library,
    compatibility,
    output_dir,
    *,
    solver_name="wfc_enhanced",
    output_size=(2, 2),
    num_outputs=1,
    seed=None,
    start_token=None,
    max_attempts=None,
    show_plots=False,
    report=print,
):
    """Generate into a new directory. Preserve completed artifacts on failure.

    Only ContradictionError causes a retry. Seeds increment from the specified
    seed, or are drawn from a local random generator and always recorded.
    """
    num_outputs = positive_int(num_outputs, "num_outputs")
    max_attempts = positive_int(
        1000 * num_outputs if max_attempts is None else max_attempts, "max_attempts"
    )
    H, W = pair(output_size, "output_size")
    if solver_name not in SOLVERS:
        raise ValueError(f"unknown solver {solver_name!r}")
    solver = SOLVERS[solver_name](library, compatibility)
    solver._validate_request(H, W, seed, start_token)
    seed = int(seed) if seed is not None else None
    if seed is not None and seed + max_attempts - 1 > np.iinfo(np.int64).max:
        raise ValueError("seed plus attempt budget must fit in a signed 64-bit integer")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    compatibility.save(output_dir / "compatibility.npz")
    if library.mode == "png":
        np.savez_compressed(
            output_dir / "extracted_patterns.npz",
            patterns=library.patterns,
            freqs=library.frequencies,
            overlap=library.overlap,
        )
        renderer = PNGRenderer(library)
        image_dir = output_dir / "images"
    else:
        renderer = RangePatternRenderer(
            library.patterns, library.index_to_width, library.index_to_height,
            context_size=20,
        )
        image_dir = output_dir / "pattern_images"
    image_dir.mkdir()
    rng = np.random.default_rng()
    grids, seeds, encoded_patterns = [], [], []
    figures = []
    attempts = 0
    duration = 0.0
    fields = ["output_index", "attempt", "seed", "duration_sec", "status", "error"]
    try:
        with (output_dir / "generation_time_log.csv").open("w", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=fields)
            writer.writeheader()
            for attempt in range(1, max_attempts + 1):
                attempts = attempt
                current_seed = (
                    int(seed + attempt - 1) if seed is not None
                    else int(rng.integers(0, np.iinfo(np.int64).max))
                )
                started = time.perf_counter()
                row = dict(
                    output_index=len(grids), attempt=attempt, seed=current_seed,
                    status="success", error="",
                )
                try:
                    grid = solver.solve(H, W, seed=current_seed, start_token=start_token)
                    if library.mode == "png":
                        image = renderer.render(grid)
                        image.save(image_dir / f"image_seed{current_seed}.png")
                        if show_plots:
                            import matplotlib.pyplot as plt

                            fig, ax = plt.subplots()
                            ax.imshow(image, cmap="gray" if image.mode == "L" else None)
                            ax.set_title(f"WFC output, seed={current_seed}")
                            ax.axis("off")
                            figures.append(fig)
                    else:
                        import matplotlib.pyplot as plt

                        encoded = renderer.grid_to_encoded_pattern(grid)
                        fig, _ = renderer.plot_output_pattern(
                            encoded, current_seed, savedir=image_dir
                        )
                        if show_plots:
                            figures.append(fig)
                        else:
                            plt.close(fig)
                        encoded_patterns.append(encoded)
                    grids.append(grid)
                    seeds.append(current_seed)
                except ContradictionError as exc:
                    row.update(status="contradiction", error=str(exc))
                except Exception as exc:
                    row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    raise
                finally:
                    row["duration_sec"] = time.perf_counter() - started
                    duration += row["duration_sec"]
                    writer.writerow(row)
                    log.flush()
                if row["status"] == "success":
                    report(
                        f"[{len(grids)}/{num_outputs}] success on attempt {attempt}, "
                        f"seed={current_seed}"
                    )
                if len(grids) == num_outputs:
                    break
    finally:
        if grids:
            np.savez_compressed(
                output_dir / "grids.npz", grids=np.stack(grids),
                seeds=np.array(seeds, dtype=np.int64),
            )
        if encoded_patterns:
            patterns = np.stack(encoded_patterns)
            filename = (
                f"wfc_outputs_{patterns.shape[1]}x{patterns.shape[2]}"
                f"_{len(patterns)}_patterns.npz"
            )
            np.savez_compressed(
                output_dir / filename,
                patterns=patterns, seeds=np.array(seeds, dtype=np.int64),
                index_to_width=dict(renderer.index_to_width),
                index_to_height=dict(renderer.index_to_height),
            )
        rate = len(grids) / attempts if attempts else 0.0
        summary = (
            f"Total attempts: {attempts}\nSuccesses: {len(grids)}/{num_outputs}\n"
            f"Success rate: {rate:.4f}\nDuration: {duration:.3f} seconds\n"
            f"Solver: {solver_name}\nMode: {library.mode}\n"
        )
        (output_dir / "generation_summary.txt").write_text(summary)
        if figures:
            import matplotlib.pyplot as plt

            try:
                if show_plots:
                    plt.show()
            finally:
                for fig in figures:
                    plt.close(fig)
    report(
        f"Saved {len(grids)}/{num_outputs} outputs after {attempts} attempts "
        f"to {output_dir}"
    )
    return GenerationResult(output_dir, len(grids), num_outputs, attempts)
