# Range-pattern WFC

Wave Function Collapse with two input modes and four solver implementations:

- **`png`** extracts overlapping pixel patches and their frequencies, builds exact overlap constraints, and reconstructs a PNG from a generated token grid.
- **`patterns`** loads encoded range patterns from an NPZ archive, applies motif/dimension constraints, and saves encoded outputs and geometry plots.

## Installation and commands

Requires Python 3.10 or newer.

```bash
python -m pip install -e '.[test]'
wfc --help
```

Without installing the package, use `python scripts/run.py` in place of `wfc`, or `PYTHONPATH=src python -m wfc`.

```bash
# Pixel overlap WFC; output is a 32×32 grid of 3×3 patches, hence 34×34 pixels.
python scripts/run.py \
  --input-mode png --input-file samples/Maze.png \
  --patch-size 3 --periodic-input --augment-rot-reflect \
  --output-size 32 32 --seed 0 --max-attempts 20 --output-dir outputs

# Encoded range patterns; 16×16 cells with 3×3 patches produce an 18×18 encoding.
python scripts/run.py \
  --input-mode patterns \
  --input-file input_samples/t5_128/encoded_patterns.npz \
  --pattern-rank 3x3_complete \
  --output-size 16 16 --seed 0 --max-attempts 20 --output-dir outputs
```

`--output-size H W` specifies **pattern cells**. For PNG patches `(Ny, Nx)` and overlap `(Oy, Ox)`, reconstructed dimensions are:

```text
height = Ny + (H - 1) * (Ny - Oy)
width  = Nx + (W - 1) * (Nx - Ox)
```

PNG patch size and overlap accept either one integer or two integers in vertical/horizontal order. Overlap defaults to patch size minus one. `--periodic-input` wraps extraction at input boundaries; output boundaries are open. Augmentation uses eight transforms for square patches and four shape-preserving transforms for rectangular patches. Palette images are converted to color pixels, and transparency is preserved. Supported pixels are 8-bit grayscale, RGB, and RGBA (including conversion from bilevel, palette, and grayscale-alpha images).

The defaults are `wfc_enhanced`, a 2×2 output grid, one output, and `3x3_complete` for range patterns. `--start-token ID` pins the top-left cell for every solver. Explicit seeds increase by one per attempt; generated random seeds are recorded. The default total attempt budget is `1000 * num_outputs`; use `--max-attempts` to bound it explicitly.

All four solvers, their shared base classes, and the solver registry are defined in `src/wfc/solvers.py`. Its `DEFAULT_SOLVER = "wfc_enhanced"` is shared by the CLI and `generate()`. Both commands above use that default; select another implementation with `--solver NAME`.

| Solver | Implementation | Characteristics |
| --- | --- | --- |
| `wfc` / `WFCSolver` | Weighted-entropy observation with AC-3 propagation; explicitly unions the allowed neighbors of each candidate pattern. | Reference implementation that is easy to inspect; more work occurs in Python loops. |
| **`wfc_enhanced` / `WFCSolverEnhanced` (default)** | Uses the same observation and propagation loop, with sparse matrix row unions and a fast path for a single candidate. | Reduces per-pattern iteration while keeping memory requirements moderate. |
| `wfc_enhanced2` / `WFCSolverEnhanced2` | AC-4 propagation maintains 32-bit support counters and incrementally updates them when candidates are removed. | Avoids repeated support calculations; the additional counter array increases memory use. |
| `mrf` / `MRFSolver` | Greedy row-major sampling constrained by the upper and left neighbors; frequency-weighted first cell and uniform subsequent choices. | Simple sequential generation that can reach a dead end and require a new attempt. |

All four implementations support both input modes through their supplied compatibility table.

WFC solvers establish initial consistency and select cells by weighted Shannon entropy. All solvers validate their completed grids. A contradiction triggers a fresh attempt; invalid inputs and unexpected errors do not. Repeating a seed with the same solver, input, and settings is deterministic within the same software environment. Different solvers need not produce identical grids or success rates.

## Range archive and compatibility rule

The existing NPZ format is retained:

```python
{
    "3x3_complete": {"patterns": integer_array},  # (K, Ny, Nx, 3)
    "another_rank": {"patterns": integer_array, "freqs": positive_frequencies},
    "index_to_height": {1: 20.0, ...},
    "index_to_width": {1: 14.0, ...},
}
```

Each rank is stored as a scalar object containing a dictionary. This legacy input format uses NumPy pickle loading, so input archives must be trusted. Other rank metadata, such as `pattern_ids`, is not interpreted as frequency data. Missing `freqs` means uniform weights.

Channels are `[motif, height_id, width_id]`. Motifs are binary; heights are constant along each row and widths along each column. Patches must be at least 3×3. The top/bottom height IDs and left/right width IDs are zero context markers; interior dimension IDs must be positive and present in the corresponding finite, positive physical-dimension mapping.

Range adjacency requires:

1. Exact motif overlap of `(Ny-1, Nx-1)`.
2. Exact overlap of the inner height/width channels after removing one context cell on each side.
3. When the inner vertical overlap is empty (`Ny=3`), vertical neighbors must share widths. When the inner horizontal overlap is empty (`Nx=3`), horizontal neighbors must share heights.

Compatibility is built directly from combined edge signatures into four CSR matrices. Opposite directions are transposes. Memory scales with the number of compatible pairs; universally compatible libraries can still have a quadratic number of edges.

## Artifacts and exit status

Each invocation creates a new run directory under `output-dir/png/` or `output-dir/<rank>/`, named with the cell dimensions and timestamp. It contains:

- `compatibility.npz`: versioned, pickle-free CSR arrays and an ordered-library/settings fingerprint.
- `grids.npz`: successful token grids and their seeds.
- `generation_time_log.csv`: every attempted seed, duration, status, and error message.
- `generation_summary.txt`: success count, attempt count, total duration, mode, and solver.
- PNG mode: `extracted_patterns.npz` and `images/image_seed*.png`.
- Patterns mode: `wfc_outputs_*_patterns.npz` and `pattern_images/pattern_seed*.png`.

Range output NPZs retain the `patterns`, `seeds`, `index_to_width`, and `index_to_height` keys consumed by `scripts/plot_patterns.py` and `scripts/pattern_to_gds.py`. Encoded outputs include one context border, whose plotted physical size defaults to 20 nm. Bounding-box conversion removes that context and uses a lower-left origin. GDS export still requires the separately installed Proteus dependency.

Completed outputs and logs are retained if later attempts fail. Exit codes are **0** when all requested outputs were saved, **1** when the attempt budget was exhausted, and **2** for argument/input/I/O errors. Unexpected implementation errors propagate immediately. Use `--show-plots` for interactive plots; default CLI execution is headless and closes figures after saving them.

To reuse a table, pass `--compatibility path/to/compatibility.npz` with the same ordered library and overlap settings. Mismatched, malformed, and old set-based tables are rejected with a rebuild instruction.

## Python API and migration

```python
from wfc import PatternLibrary, CompatibilityTable, WFCSolverEnhanced, PNGRenderer

library = PatternLibrary.from_png("samples/Chess.png", patch_size=3)
compatibility = CompatibilityTable.build(library)
solver = WFCSolverEnhanced(library, compatibility)
grid = solver.solve(16, 16, seed=0)
PNGRenderer(library).render(grid).save("generated.png")
```

For range inputs, use `PatternLibrary.from_npz(path, pattern_rank=...)` and `RangePatternRenderer(library.patterns, library.index_to_width, library.index_to_height)`. Its `grid_to_encoded_pattern(grid)`, `pattern_decode(pattern)`, `plot_output_pattern(pattern, seed)`, and `pattern_to_bbox_list(pattern)` methods handle reconstruction and decoding. Programmatic plotting returns figures for the caller to close.

Solver implementations and shared classes now live in `wfc.solvers`; use that module instead of the removed `wfc.base`, `wfc.wfc_solver`, `wfc.wfc_solver_enhance`, `wfc.wfc_solver_enhance2`, and `wfc.mrf_solver` modules. Top-level imports such as `from wfc import WFCSolverEnhanced, ContradictionError` remain supported. Import the registry and default with `from wfc.solvers import SOLVERS, DEFAULT_SOLVER`.

This module consolidation preserves the solver constructor and `solve()` signatures, algorithms, fixed-seed behavior, and versioned compatibility caches.

The earlier sparse-pipeline refactor introduced these API changes:

- `PatternLibrary` takes `(patterns, frequencies=None, overlap=None, mode="png", ...)`; patch dimensions are inferred. `patterns` and `frequencies` replace `idx2pattern` and `freqs`.
- `from_png(..., patch_size=...)` replaces the `N` argument; `from_npz` replaces `from_extracted_patterns`.
- `CompatibilityTable.build(library)` replaces all library compatibility builders. There is one supported range rule.
- Solvers now receive `(library, compatibility)`. Mutable `allow`, `T`, and `transition_matrices` fields are removed.
- `ContradictionError`, a `RuntimeError` subclass, represents retryable generation failure. Grid validation failures indicate invalid data or an implementation error.
- Old compatibility caches must be rebuilt. Existing range input/output archives retain their structure. Exact outputs from earlier solver versions are not preserved.

The implementation is separated into pattern loading/validation, sparse compatibility, one `solvers.py` module containing the shared infrastructure and four algorithms, renderers, generation/persistence, and CLI parsing. Pandas is no longer required.

## Tests and benchmarks

```bash
python -m pytest -q
python -m pytest -q -m 'not integration'
python scripts/benchmark_wfc.py --output /tmp/wfc-benchmark.json
```

Integration tests use local `samples/` images and `input_samples/t5_128/encoded_patterns.npz`; they skip when those optional assets are absent. Unit tests synthesize their own fixtures. Coverage includes independent pairwise compatibility checks, exhaustive small constraint graphs, start-token enforcement, contradictions, rectangular extraction, palette/alpha reconstruction, cache validation, partial output persistence, and AC-4 counts above 32,767.

The benchmark runs each enhanced solver/grid combination in a fresh process, tries seeds 0–19 until the first success, and records loading/building time, solve/reconstruction time, attempts, and peak RSS. It validates all completed grids and encoded outputs. Its exit status is nonzero if a case has no success or exceeds the default 1 GiB memory target. Timings depend on the machine and seed sequence; failed attempts are included.

Local validation on 2026-12-10 passed 120 tests and produced valid outputs for every benchmark size (2, 4, 8, and 16). For the full 16,387-pattern default rank, the sparse compatibility arrays occupied 40.1 MB. The 16×16 measurements were:

| Solver | Load/build | Solve/reconstruct | Peak RSS | Successful seed |
| --- | ---: | ---: | ---: | ---: |
| `wfc_enhanced` | 0.12 s | 25.90 s | 163.6 MiB | 0 |
| `wfc_enhanced2` | 0.13 s | 6.16 s | 222.4 MiB | 0 |

The previous range compatibility builder alone peaked at approximately 4.2 GiB on the same archive. These figures are observations from one local run, not runtime guarantees.
