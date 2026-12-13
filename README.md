# Range-pattern WFC

Wave Function Collapse with independent patch sources, adjacency rules, solvers, and output adapters. Standard pixel overlap WFC is the default: extract patches, match their overlapping pixels, and reconstruct an image. The range-pattern application reuses the same patch container and solvers with its own compatibility rule and geometry decoder.

## Architecture

```mermaid
flowchart LR
    A[PNG sample] --> B[Extract patches]
    C[Pre-extracted NPZ] --> D[PatternLibrary]
    B --> D
    D --> E[Compatibility rule]
    E --> F[CompatibilityTable]
    F --> G[Solver]
    D -->|frequencies| G
    G --> H[Integer token grid]
    H --> I[Reconstruct]
    D --> I
    I --> J[Decode]
    D -->|encoding metadata| J
    J --> K[Render / export]
```

The boundaries are explicit:

1. **Source → patches.** `PatternLibrary` stores ordered `(K, Ny, Nx, C)` nonnegative integer patches, positive frequencies, overlap, and JSON-compatible metadata. It has no application mode. Patches can be extracted from an array/PNG or loaded from an NPZ. Overlap defaults to `(Ny-1, Nx-1)`.
2. **Patches + rule → compatibility table.** `OverlapRule` matches all channels in the overlap. `RangeRule` matches motifs and interior dimension IDs while accounting for context boundaries. The same library can be passed to either rule; the choice is explicit.
3. **Table + optional frequencies → token grid.** Every solver accepts `Solver(compatibility, frequencies=None)` and returns an `(H, W)` integer array. Each value indexes one patch. Solvers do not inspect patches, rule names, file formats, or dimension mappings. Omitted frequencies mean uniform weights.
4. **Grid + patches → reconstructed numeric data → decoded output → visualization.** `reconstruct()` assembles the selected patches. `decode()` interprets channels and metadata. `render()` writes images; `save_batch()` writes application-specific numeric exports. Saved grids can run through these stages again without a solver.

| Module | Responsibility |
| --- | --- |
| `src/wfc/patterns.py` | Generic immutable patch library and array-window extraction |
| `src/wfc/sources.py` | PNG reading, portable patch/grid archives, legacy input adapters |
| `src/wfc/compatibility.py` | Rule interface, exact overlap rule, sparse tables and cache validation |
| `src/wfc/solvers.py` | Shared solver infrastructure, all four algorithms, registry and default |
| `src/wfc/outputs.py` | Output adapter interface, overlap reconstruction, pixel decoding/rendering |
| `src/wfc/applications/range_patterns.py` | Range rule, legacy range loading, reconstruction and physical geometry |
| `src/wfc/pipeline.py` | Generation, retries, persistence, independent output stages |
| `src/wfc/cli.py` | Compose sources, rules, solvers and output adapters |
| `src/wfc/validation.py` | Shared integer, frequency and token-grid validation |

## Installation and commands

Requires Python 3.10 or newer.

```bash
python -m pip install -e '.[test]'
wfc generate --help
wfc render --help
```

Without installing, replace `wfc` with `python scripts/run.py`, or use `PYTHONPATH=src python -m wfc`.

```bash
# Standard pixel overlap WFC: 32×32 tokens, 3×3 patches, 34×34 output pixels.
wfc generate \
  --sample samples/Maze.png \
  --patch-size 3 --periodic-input --augment-rot-reflect \
  --output-size 32 32 --seed 0 --max-attempts 20 --output-dir outputs

# Range application: explicitly choose its compatibility rule.
# A 16×16 grid of 3×3 patches reconstructs an 18×18 encoding.
wfc generate \
  --patches input_samples/t5_128/encoded_patterns.npz \
  --rule range --pattern-rank 3x3_complete \
  --output-size 16 16 --seed 0 --max-attempts 20 --output-dir outputs

# Reuse extracted pixel patches in a later generation.
wfc generate --patches outputs/GENERATE_RUN/patches.npz \
  --rule overlap --output-size 16 16 --seed 1 --output-dir outputs

# Generate only numeric artifacts; no decoding or visualization is required.
wfc generate --patches input_samples/t5_128/encoded_patterns.npz \
  --rule range --grid-only --seed 0 --output-dir outputs

# Render every saved grid in the batch without solving again.
wfc render --grids outputs/GENERATE_RUN/grids.npz \
  --patches outputs/GENERATE_RUN/patches.npz --output-dir previews
```

Replace `GENERATE_RUN` with the run directory printed by `generate`.

| Option | Meaning / default |
| --- | --- |
| `--sample PNG` / `--patches NPZ` | Mutually exclusive patch sources; neither selects the rule |
| `--rule overlap\|range` | `overlap` when building a table; otherwise use the loaded table's recorded rule |
| `--compatibility NPZ` | Reuse a table with the same ordered patches and overlap; an explicit `--rule` must match |
| `--decoder auto\|pixels\|range` | `auto` reads the library's encoding metadata, independently of its rule |
| `--grid-only` | Skip reconstruction, decoding, rendering and application exports |
| `--overlap N` / `--overlap Oy Ox` | Explicit override, otherwise the saved overlap, otherwise patch size minus one |
| `--patch-size`, `--periodic-input`, `--augment-rot-reflect` | Extraction options for `--sample` only |
| `--pattern-rank` | Only for legacy multi-rank archives; default `3x3_complete` |
| `--solver` | `wfc_enhanced` |
| `--output-size H W`, `--num-outputs` | `2 2` token cells, one output |

`auto` recognizes PNG extraction, legacy PNG patch exports, legacy range archives, and encoding metadata in portable archives. Unknown encodings require an explicit decoder or `--grid-only`; neither the filename nor the rule determines the decoder. A selected decoder must support the library's channels and reconstruction layout. A valid token grid can still fail reconstruction or decoding if the chosen output adapter is incompatible.

`--output-size` counts **patch tokens**, not pixels. For patches `(Ny, Nx)` with overlap `(Oy, Ox)`, reconstruction dimensions are:

```text
height = Ny + (H - 1) * (Ny - Oy)
width  = Nx + (W - 1) * (Nx - Ox)
```

Patch size and overlap accept one integer or two in vertical/horizontal order. `--periodic-input` wraps extraction at sample boundaries; output boundaries remain open. Augmentation uses eight transforms for square patches and four shape-preserving transforms for rectangular patches. PNG loading supports 8-bit grayscale, RGB, and RGBA, with normalization of bilevel, palette, and grayscale-alpha images and preservation of transparency.

`--start-token ID` pins the top-left cell for every solver. Explicit seeds increase by one per attempt; random seeds are recorded. The default attempt budget is `1000 * num_outputs`; use `--max-attempts` to bound it. Only solver contradictions trigger another attempt.

## Four solvers

All implementations and shared classes live in `src/wfc/solvers.py`. Its `DEFAULT_SOLVER = "wfc_enhanced"` is shared by the CLI and Python pipeline.

| Solver | Implementation | Characteristics |
| --- | --- | --- |
| `wfc` / `WFCSolver` | Weighted-entropy observation with AC-3 propagation; explicitly unions the allowed neighbors of candidate tokens. | Reference implementation with more work in Python loops. |
| **`wfc_enhanced` / `WFCSolverEnhanced` (default)** | Same observation and propagation loop, with sparse matrix row unions and a fast path for a single candidate. | Reduces per-token iteration with moderate memory requirements. |
| `wfc_enhanced2` / `WFCSolverEnhanced2` | AC-4 propagation with 32-bit support counters updated when candidates are removed. | Avoids repeated support calculations; uses additional counter memory. |
| `mrf` / `MRFSolver` | Greedy row-major sampling constrained by upper and left neighbors; frequency-weighted first cell and uniform subsequent choices. | Simple sequential generation that can reach a dead end and require another attempt. |

WFC solvers establish initial consistency and select cells by weighted Shannon entropy. All four validate their completed grids against the table. Repeating a seed with the same solver, table, weights, and settings is deterministic within the same software environment. Different solvers need not produce the same grid or success rate.

## Range application

The existing multi-rank input archive remains supported:

```python
{
    "3x3_complete": {"patterns": integer_array},  # (K, Ny, Nx, 3)
    "another_rank": {"patterns": integer_array, "freqs": positive_frequencies},
    "index_to_height": {1: 20.0, ...},
    "index_to_width": {1: 14.0, ...},
}
```

Each rank is a scalar object containing a dictionary. This legacy format requires NumPy pickle loading and must come from a trusted source. Portable `patches.npz` files do not use pickle. Missing `freqs` means uniform weights; other legacy rank fields, such as `pattern_ids`, are not interpreted as frequencies.

Channels are `[motif, height_id, width_id]`. Motifs are binary; height IDs are constant along rows and width IDs along columns. Patches must be at least 3×3. The top/bottom height IDs and left/right width IDs are zero context markers; interior dimension IDs are positive.

`RangeRule` requires maximum overlap `(Ny-1, Nx-1)` and checks:

1. Exact motif overlap.
2. Exact overlap of the inner height/width channels after removing one context cell on each side.
3. For an empty inner vertical overlap (`Ny=3`), matching widths between vertical neighbors. For an empty inner horizontal overlap (`Nx=3`), matching heights between horizontal neighbors.

Compatibility is built from combined edge signatures into four CSR matrices. Opposite directions are transposes. Memory scales with compatible pairs; universally compatible libraries can still have a quadratic number of edges.

Physical dimension mappings are **only required during decoding**. A range library without them can build a table and generate token grids. `RangeOutputAdapter.reconstruct()` stitches motifs and rebuilds the global dimension-ID fields. `decode()` resolves IDs using metadata and returns a `RangeGeometry` containing `motif`, `heights`, and `widths`. Referenced physical dimensions must be finite and positive.

Range output NPZs retain the `patterns`, `seeds`, `index_to_width`, and `index_to_height` keys consumed by `scripts/plot_patterns.py` and `scripts/pattern_to_gds.py`. Encoded outputs include one context border, whose physical size defaults to 20 nm. `RangeGeometry.to_bbox_list()` removes context and uses a lower-left origin. GDS export requires the separately installed Proteus dependency.

## Artifacts, recovery and cache identity

`generate` creates `output-dir/generate_HxW_TIMESTAMP/` containing:

- `patches.npz`: ordered patches, frequencies, overlap and encoding metadata for either application.
- `compatibility.npz`: versioned sparse adjacency table and its rule identity.
- `grids.npz`: successful `(B, H, W)` token grids, seeds and the patch-library fingerprint; present when at least one solve succeeded.
- `generation_time_log.csv` and `generation_summary.txt`: attempts, statuses, durations, solver, rule and decoder.
- When visualization is enabled: `render_log.csv`, with separate `reconstruct`, `decode`, `render`, and `export` stages.
- Pixel output: `images/image_seed*.png`.
- Range output: `pattern_images/pattern_seed*.png` and `wfc_outputs_*_patterns.npz`.

Every successful grid is persisted at the end of the solve loop, **before output processing starts**. Partial successes also survive attempt exhaustion or a later solver error. Output-stage failures are reported without rerunning the solver; fix the decoder metadata or output issue and use `wfc render`. Rendering creates `output-dir/render_TIMESTAMP/` and processes the whole saved batch.

Portable patches, grids and compatibility archives are pickle-free. Patch metadata is JSON; mapping keys are stored as strings. Legacy range visualization exports retain their original pickled dictionaries for downstream tools.

A library fingerprint binds ordered patch bytes, shape, dtype and overlap. Frequencies and decoder metadata are excluded, allowing weight changes or dimension-mapping repairs without changing token meaning. Both grid loading and compatibility reuse reject a different library/order/layout. Compatibility caches additionally store rule name, version and parameters. Old compatibility caches must be rebuilt; their current schema version is **2**.

Exit codes: **0** for a complete generation/render, **1** for exhausted generation attempts, **2** for argument/input/I/O or output-stage failures. Unexpected solver implementation errors propagate. `--show-plots` enables interactive viewing; the default CLI is headless and closes its figures.

## Python API

```python
from pathlib import Path
from wfc import (
    OverlapRule, PixelOutputAdapter, WFCSolverEnhanced,
    build_compatibility, extract_png,
)

library = extract_png("samples/Chess.png", patch_size=3)
table = build_compatibility(library, OverlapRule())
grid = WFCSolverEnhanced(table, library.frequencies).solve(16, 16, seed=0)

output = PixelOutputAdapter()
reconstructed = output.reconstruct(library, grid)
pixels = output.decode(reconstructed, library.metadata)
output.render(pixels, seed=0, directory=Path("preview"))
```

For pre-extracted data, use `load_patches(path, pattern_rank=...)`. For raw array extraction, use `extract_patches(sample, patch_size=...)`. For range constraints and output, explicitly select `RangeRule()` and `RangeOutputAdapter()`.

```python
from wfc import RangeOutputAdapter, RangeRule, build_compatibility, generate, load_patches

library = load_patches("input_samples/t5_128/encoded_patterns.npz")
table = build_compatibility(library, RangeRule())
result = generate(
    library, table, "my-run", output=RangeOutputAdapter(),
    output_size=(4, 4), seed=0, max_attempts=20,
)
```

Unlike CLI auto-decoding, Python `generate(..., output=None)` defaults to saving grids only. Use `save_patches` / `load_patches`, `save_grids` / `load_grids`, and `render_saved_grids(..., output=...)` to separate generation and visualization. `render_grids` accepts an in-memory grid batch. Its output adapter implements the `OutputAdapter` protocol in `wfc.outputs`.

To add an adjacency rule, implement the `CompatibilityRule` protocol in `wfc.compatibility`: `name`, integer `version`, JSON-compatible `parameters`, and `build(library)` returning four reciprocal boolean `(K, K)` matrices in `[UP, RIGHT, DOWN, LEFT]` order. Pass it to `build_compatibility(library, rule)`. No solver change is needed. Applications with different reconstruction or channel meanings provide their own output adapter. For constraints without patches, construct a bare `CompatibilityTable(matrices)` and pass it directly to a solver.

### Migration from 0.2

| Previous API / CLI | Current API / CLI |
| --- | --- |
| `--input-mode png --input-file FILE` | `generate --sample FILE` |
| `--input-mode patterns --input-file FILE` | `generate --patches FILE --rule range` |
| `PatternLibrary.from_png(...)` | `extract_png(...)` |
| `PatternLibrary.from_npz(...)` | `load_patches(...)` |
| `PatternLibrary(..., mode=..., index_to_width=..., index_to_height=...)` | Generic `PatternLibrary(..., metadata={...})`; choose the rule/output separately |
| `CompatibilityTable.build(library)` | `build_compatibility(library, rule)`; default `OverlapRule()` |
| `Solver(library, compatibility)` | `Solver(compatibility, library.frequencies)` |
| `PNGRenderer` / `RangePatternRenderer` in `wfc.renderer` | `PixelOutputAdapter` / `RangeOutputAdapter`, with separate reconstruction/decoding/rendering |
| PNG-only `extracted_patterns.npz` export | Portable `patches.npz` for every source; old PNG exports remain readable |

Dimension mappings now belong in `library.metadata`; they are no longer dedicated library fields. Solver algorithms and fixed-seed behavior are preserved by this refactor. Compatibility caches from 0.2 require rebuilding. Old `grids.npz` files lack a library binding and cannot be used by the new `render` command; regenerate them, or use the Python array API with a verified matching library. Existing legacy range input and visualization-output formats remain supported.

## Tests and benchmarks

```bash
python -m pytest -q
python -m pytest -q -m 'not integration'
python scripts/benchmark_wfc.py --output /tmp/wfc-benchmark.json
```

Integration tests use local `samples/` images and `input_samples/t5_128/encoded_patterns.npz`, skipping them when absent. Tests cover independent pairwise compatibility oracles, exhaustive small constraint graphs, start-token enforcement, contradictions, rectangular extraction, palette/alpha reconstruction, AC-4 counters above 32,767, portable source roundtrips, custom rules, solver independence, cache/grid mismatches, standalone rendering, and recovery after output failure.

The benchmark runs each solver/grid combination in a fresh process, tries seeds 0–19 until success, and records loading/building time, solve/reconstruction time, attempts, and peak RSS. It validates completed grids and decoded geometry. Exit status is nonzero if a case has no success or exceeds the default 1 GiB memory target.

Historical measurements from 2026-12-10, before the source/rule/output separation, used the full 16,387-pattern default range rank. Sparse compatibility arrays occupied 40.1 MB. The 16×16 measurements were:

| Solver | Load/build | Solve/reconstruct | Peak RSS | Successful seed |
| --- | ---: | ---: | ---: | ---: |
| `wfc_enhanced` | 0.12 s | 25.90 s | 163.6 MiB | 0 |
| `wfc_enhanced2` | 0.13 s | 6.16 s | 222.4 MiB | 0 |

These are observations from one local run, not runtime guarantees.
