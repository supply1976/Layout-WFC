# Range-pattern WFC

Wave Function Collapse with independent sample loading, patch extraction, compatibility rules, solvers, and output adapters. Standard pixel overlap WFC and squish geometry share the same token-grid solvers.

## Architecture

```mermaid
flowchart LR
    A[PNG pixels or squish NPZ] --> B[Encode / extract patches]
    B --> D[PatternLibrary]
    C[Portable patches NPZ] --> D
    D --> E[Compatibility rule]
    E --> F[CompatibilityTable]
    F --> G[Solver]
    D -->|frequencies| G
    G --> H[Integer token grid]
    H --> I[Reconstruct]
    D --> I
    I --> J[Decode]
    D -->|metadata| J
    J --> K[Render / export]
```

1. **Source → patches.** A `PatternLibrary` holds ordered `(K, Ny, Nx, C)` integer patches, frequencies, overlap and JSON metadata. Extracted libraries also record an optional `source_grid` of original patch positions. Patches can be extracted from samples or loaded from a portable archive.
2. **Patches + rule → table.** `OverlapRule` matches all channels exactly across overlaps. `RangeRule` matches motifs exactly and compares dimension IDs where both patches specify a nonzero value.
3. **Table + frequencies → token grid.** Each solver receives `Solver(compatibility, frequencies=None)` and returns an `(H, W)` integer array of patch IDs. Omitted frequencies mean uniform weights. Solvers do not interpret inputs, patches, rule names or geometry.
4. **Grid → reconstruction → decoding → visualization/export.** Output adapters assemble patches, interpret their channels, and save physical geometry or images. Saved grids can be rendered again without solving.

Optional candidate filters run after compatibility validation and before a grid is accepted. A rejected candidate consumes an attempt and generation tries another seed. This selection step does not change extraction, compatibility rules, solver weights, or dimension mappings.

| Module | Responsibility |
| --- | --- |
| `src/wfc/patterns.py` | Generic patch library, windows, spatial transforms and deduplication |
| `src/wfc/sources.py` | PNG reading, sample dispatch, original-input reconstruction/TXT, portable patches and grid archives |
| `src/wfc/archives.py` | Shared NPZ loading and consistent container/array parse errors |
| `src/wfc/compatibility.py` | Rule interface, exact overlap rule, sparse tables and cache validation |
| `src/wfc/solvers.py` | All four solvers, their shared infrastructure, registry and default |
| `src/wfc/outputs.py` | Output adapter interface and pixel reconstruction/decoding/rendering |
| `src/wfc/applications/range_patterns.py` | Squish validation, encoding/extraction, range rule and physical output |
| `src/wfc/pipeline.py` | Generation, retries, persistence and independent output stages |
| `src/wfc/filters.py` | Application-independent candidate assessment/filter interface |
| `src/wfc/applications/diversity.py` | Squish motif diversity and duplicate acceptance criteria |
| `src/wfc/cli.py` | Compose sources, rules, solvers and output adapters |
| `src/wfc/validation.py` | Shared integer, frequency and token-grid validation |

## Installation and commands

Requires Python 3.10 or newer.

```bash
python -m pip install -e '.[test]'
wfc generate --help
wfc render --help
```

Without installing, use `PYTHONPATH=src python -m wfc` from the repository root.

```bash
# Standard pixel overlap: 32×32 tokens, 3×3 patches, 34×34 output pixels.
wfc generate \
  --sample samples/bitmaps/Maze.png \
  --patch-size 3 --periodic-input --augment-rot-reflect \
  --output-size 32 32 --seed 0 --max-attempts 20 --output-dir outputs

# Squish geometry: extract patches inline and explicitly select the range rule.
wfc generate \
  --sample samples/squish_patterns/layout_002.npz \
  --rule range --patch-size 3 \
  --output-size 16 16 --seed 0 --max-attempts 20 --output-dir outputs

# Reuse patches and their layout/metadata; no sample extraction occurs.
wfc generate --patches outputs/GENERATE_RUN/patches.npz \
  --rule range --output-size 8 8 --seed 1 --output-dir outputs

# Only generate numeric artifacts; skip all output stages.
wfc generate --sample samples/squish_patterns/layout_002.npz \
  --rule range --grid-only --seed 0 --output-dir outputs

# Reconstruct and render every saved grid without running a solver.
wfc render --grids outputs/GENERATE_RUN/grids.npz \
  --patches outputs/GENERATE_RUN/patches.npz --output-dir previews
```

Replace `GENERATE_RUN` with the directory printed by `generate`.

| Option | Meaning / default |
| --- | --- |
| `--sample PNG\|NPZ` / `--patches NPZ` | Mutually exclusive sample extraction or pre-extracted patches |
| `--rule overlap\|range` | `overlap` when building; otherwise the loaded table's recorded rule. Choose `range` for squish patches. |
| `--compatibility NPZ` | Reuse a table with the same ordered patches/layout; explicit `--rule` must match |
| `--decoder auto\|pixels\|range` | `auto` uses encoding metadata, independently of the selected rule |
| `--grid-only` | Skip reconstruction, decoding, rendering and application exports |
| `--patch-size N` / `--patch-size Ny Nx` | Default `3`; squish patches require at least 3 on both axes |
| `--overlap N` / `--overlap Oy Ox` | Override, otherwise saved overlap, otherwise patch size minus one |
| `--periodic-input`, `--augment-rot-reflect` | Sample extraction options; also supported for squish samples |
| `--solver` | `wfc_enhanced` |
| `--use-original-weight [True\|False]` | Default `False`: all tokens have uniform weight. `True` (or the flag alone) uses original extraction frequencies. |
| `--output-size H W`, `--num-outputs` | Default `2 2` token cells, one output |
| `--min-distinct-rows N`, `--min-distinct-cols N` | Squish only: minimum distinct binary motif rows/columns in each accepted output; disabled by default |
| `--unique-motifs` | Squish only: reject exact motif duplicates within this batch; disabled by default |

Extraction options require `--sample`. `--patches` accepts only the portable format produced by `save_patches` or a generation run. Both sources use the same rule/solver/output interfaces. The source does not automatically choose a compatibility rule. Unknown encoding metadata requires an explicit decoder or `--grid-only`.

`--periodic-input` wraps sample boundaries during extraction; output boundaries are open. Augmentation uses eight transforms for square patches and four shape-preserving transforms for rectangular patches. PNG supports 8-bit grayscale, RGB and RGBA, normalizing bilevel/palette/grayscale-alpha input and preserving transparency.

`--start-token ID` pins the top-left token. IDs are **0-based**; `input_grid.txt` shows their positions in the original input (see below). Explicit seeds increase by one per attempt; random seeds are recorded. The default budget is `1000 * num_outputs`; use `--max-attempts` to bound it. Contradictions after random choices trigger another attempt. WFC contradictions during initial propagation or propagation of a fixed start token stop immediately: no random choice has occurred, so changing seeds cannot help. The reason is printed and saved in `generation_summary.txt`.

Generation defaults to **uniform weights** for every source and solver. Enable `--use-original-weight True` to use the original patch occurrence counts, including augmentation counts when extraction used augmentation. `--use-original-weight False` explicitly selects uniform weights; the flag alone is shorthand for `True`. Boolean values are case-insensitive. When reusing `--patches`, the flag selects the archive's stored frequencies. Original frequencies are always preserved in `patches.npz`, including runs generated with uniform weights.

Generation prints the selected setting: `Weights: uniform` by default, or `Weights: from input` when original weights are enabled, even if those input counts happen to be equal. MRF additionally reports that weights apply to its first cell only. `Augmentation: enabled` or `disabled` describes the patch extraction settings, which are saved in patch metadata and retained when using `--patches`. If that metadata is absent, the status is `unknown`. Both settings are included in `generation_summary.txt`.

```bash
# Explicitly use the extracted patch distribution.
wfc generate --sample samples/squish_patterns/layout_002.npz \
  --rule range --use-original-weight True --output-dir outputs
```

## Squish samples and encoding

A squish sample is a pickle-free NPZ with these required keys:

| Key | Shape | Values |
| --- | --- | --- |
| `motif` | `(rows, cols)` | Nonempty 2D binary array: 0 or 1 |
| `widths` | `(cols,)` | Finite, strictly positive floats, one width per column |
| `heights` | `(rows,)` | Finite, strictly positive floats, one height per row |

Missing keys, nonbinary motifs, non-vector dimensions, inconsistent lengths, or invalid dimensions raise an error before generation. Dimensions must remain finite and strictly positive after conversion to float64. Coordinates start at the **top-left**: rows advance downwards and columns to the right. Dimension values retain the input's physical units.

For example:

```python
np.savez_compressed(
    "sample.npz",
    motif=np.array([[0, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.uint8),
    widths=np.array([10., 20., 10.]),
    heights=np.array([5., 15., 5.]),
)
```

Encoding produces a `(rows, cols, 3)` integer array with channels **`[motif, height_id, width_id]`**. It represents geometry; its values are not RGB colors. Sorted unique physical dimensions receive IDs starting at **1**, and repeated values share an ID. The `index_to_width` and `index_to_height` mappings are saved in patch metadata. Dimensions are compared exactly, without rounding or quantization.

For each extracted patch:

- Preserve the binary motif, including its boundary cells.
- Set the width channel's first and last **columns** to `0`.
- Set the height channel's first and last **rows** to `0`.
- Deduplicate **after** masking and sum the occurrence counts as frequencies.

`0` is a dimension wildcard, not a physical width/height. For square-patch augmentation, the dictionaries include dimensions from both axes so a quarter-turn can swap height and width channels correctly. Reflections reverse the relevant spatial order. Non-square patches use only 0°/180° rotations and their reflections.

`RangeRule` requires maximum overlap `(Ny-1, Nx-1)`. Motif overlaps must match exactly. Dimension IDs must match wherever both patches specify them; wildcard dimensions impose no constraint. The rule only needs integer IDs, while decoding needs the physical mappings.

Four CSR adjacency matrices are built using edge signatures. Opposite directions are transposes. Memory scales with compatible pairs; universally compatible libraries can still have quadratically many edges.

### Squish diversity and patch size

Uniform token weights do not make valid output geometries equally likely, and a different seed does not guarantee a different kind of shape. Every row shares one height and every column shares one width. Matching those IDs can therefore constrain patches across an entire output row or column. Larger patches retain longer sequences of exact dimensions as well as larger motif neighborhoods, often leaving fewer ways to recombine them.

For the local `layout_002.npz` sample, tested with `wfc_enhanced`, uniform weights, a 64×64 token grid, seeds 0–2, and no augmentation or periodic input:

| Patch size | Extracted tokens | Observed limitation |
| --- | --- | --- |
| 3 | 569 | Two successful attempts produced stripes with only 2–3 distinct motif rows; one attempt contradicted |
| 4 | 750 | Initial propagation left only 36 candidates at the central cell; all three outputs repeated strip-like motifs |
| 5 | 702 | The downward compatibility graph is acyclic, with a longest path of 26 tokens; a height of 64 is impossible for every seed |

`--periodic-input` adds patches crossing the input boundary. In these tests, patch sizes 4 and 5 then generated repeated copies of the sample, often after just one random collapse. This enables repetition but does not by itself create new arrangements.

`--augment-rot-reflect` expands the allowed patch library and can increase variety. With patch size 3, the same three seeds all succeeded, but repetitive regions remained. Use this as a starting point for exploration, not a guarantee of diverse layouts:

```bash
wfc generate --sample samples/squish_patterns/layout_002.npz \
  --rule range --patch-size 3 --augment-rot-reflect \
  --output-size 64 64 --num-outputs 3 --seed 0 --max-attempts 20 \
  --output-dir outputs
```

Changing weights only changes selection among compatible tokens; it cannot add missing transitions. To search for varied outputs while retaining exact widths and heights, use candidate acceptance criteria:

```bash
wfc generate --sample samples/squish_patterns/layout_002.npz \
  --rule range --patch-size 3 --augment-rot-reflect \
  --output-size 64 64 --num-outputs 3 \
  --min-distinct-rows 8 --min-distinct-cols 8 --unique-motifs \
  --seed 0 --max-attempts 20 --output-dir outputs
```

Every candidate is still solved as a complete three-channel patch grid. The filter reconstructs it, checks agreement of the dimension IDs, removes the wildcard border, and counts distinct **binary motif** rows and columns. A straight stripe pattern has repeated rows or columns; these thresholds reject it. `--unique-motifs` additionally rejects an identical motif already accepted in this run, even when its physical dimensions differ. Rotations, reflections and translations are not normalized for this comparison.

In a local run of this command, five attempts produced three accepted outputs: seed 0 was rejected (11 distinct rows, 7 columns), seed 3 contradicted, and seeds 1, 2 and 4 passed with row/column counts of 55/19, 17/50 and 44/26. Every specified dimension ID in every placed patch was checked against the reconstructed output. These counts describe the measured run, not a guarantee for other samples or software environments.

These criteria measure repetition, not semantic shape quality, and do not guarantee every accepted pair looks very different. They preserve all existing constraints and keep the default uniform solver weights. They select a subset of the solver's valid candidates; they do not separate shape generation from dimension assignment, quantize dimensions, or manufacture new patches. The same options work with saved range `--patches`, cached compatibility tables, all four solvers, and `--grid-only`.

Rejected candidates and solver contradictions both consume `--max-attempts`. Rejections are reported with row/column counts, recorded as `rejected` in `generation_time_log.csv`, and counted in `generation_summary.txt`. The CSV's optional `selection` column also records counts for accepted candidates. Only accepted grids are saved/rendered. Exhausting the budget returns status 1 and preserves partial results. Increasing the budget searches more seeds but cannot overcome an impossible compatibility table, such as the nonperiodic 5×5 example above.

Use patch size 3 and augmentation when the allowed transformations suit the application, request several outputs, and choose explicit acceptance thresholds. For stricter patch sizes or a fixed unaugmented library, lower the requested output size or supply additional compatible sample data if the search cannot meet those thresholds.

## Reconstruction and physical output

`--output-size H W` counts tokens. For pixel patches `(Ny, Nx)` with overlap `(Oy, Ox)`, the reconstructed image size is:

```text
height = Ny + (H - 1) * (Ny - Oy)
width  = Nx + (W - 1) * (Nx - Ox)
```

Range reconstruction assembles motifs and interior dimension IDs using stride 1. The complete encoding has shape `(H + Ny - 1, W + Nx - 1, 3)`, including one wildcard border on each side. That border has no defined physical dimensions. Decoding removes it and returns a `RangeGeometry` with shape **`(H + Ny - 3, W + Nx - 3)`**. With 3×3 patches, an H×W token grid therefore produces H×W physical cells.

The decoder never invents a size for wildcard IDs. Decoded geometry uses the top-left origin throughout. `RangeGeometry.to_bbox_list()` returns `[x0, y0, x1, y1]` rectangles in that coordinate system. GDS conversion explicitly requests `origin="bottom-left"`.

Physical outputs are written to `squish_patterns/pattern_seed*.npz` using **the same `motif`, `widths`, `heights` schema as input**. They can be passed to `--sample` again if large enough for the requested patches. All artifacts use numeric arrays or JSON metadata; none require pickle.

```bash
# Plot any input or generated squish sample.
python scripts/plot_patterns.py samples/squish_patterns/layout_002.npz \
  --output-dir previews

# GDS/OAS export requires the separately installed Proteus package.
python scripts/pattern_to_gds.py outputs/GENERATE_RUN/squish_patterns/pattern_seed0.npz \
  --output geometry.oas
```

## Original input token grid and start tokens

Every `generate --sample ...` run saves **`input_grid.txt`** before solving, including `--grid-only` runs and runs that later contradict. It contains the original input's patch IDs, while `grids.npz` contains generated grids. The same source grid and reconstruction metadata are preserved in `patches.npz`; reusing that archive with `--patches` writes the TXT again.

The matrix uses the final library's **0-based token IDs**, in the original input orientation. Rows and columns are also 0-based, with the origin at the top-left: `grid[y, x]` is the ID of the patch whose top-left corner is at input cell `(y, x)`. Repeated patches share IDs. Augmentation can change IDs but does not rotate or enlarge the source grid. Changing uniform/original weights does not change its IDs.

For input shape `(rows, cols)` and patch size `(Ny, Nx)`:

| Extraction | Source token matrix shape |
| --- | --- |
| Nonperiodic | `(rows - Ny + 1, cols - Nx + 1)` |
| Periodic | `(rows, cols)`; patches at the edges wrap around |

Source extraction always uses **stride 1**, including PNG libraries whose generation overlap is overridden. This source matrix must therefore be reconstructed using `reconstruct_input(library)`, which uses the recorded extraction layout. Generated grids still use the library's generation stride.

For `layout_002.npz` with nonperiodic 3×3 patches, `input_grid.txt` is **28×29** and the original motif is **30×31**. Squish patches discard boundary dimensions during wildcard masking, so source metadata additionally records the original first/last widths and heights. `reconstruct_input()` uses these values to restore the entire original geometry. Generated output decoding continues to remove the wildcard border; pinning a start token makes its local `(1, 1)` cell the first physical output cell.

TXT headers are `#` comments containing source/grid shapes, patch size, extraction/generation strides, periodic/augmentation settings, the library fingerprint and JSON metadata (including dimension maps and source boundaries). Data rows contain only aligned integer IDs, so NumPy can read them directly:

```python
from pathlib import Path
import numpy as np
from wfc import load_patches, reconstruct_input

run = Path("outputs/GENERATE_RUN")  # Use the directory printed by generate.
ids = np.loadtxt(run / "input_grid.txt", dtype=np.int64, ndmin=2)
library = load_patches(run / "patches.npz")
np.testing.assert_array_equal(ids, library.source_grid)
print("Start token for the patch anchored at row 10, column 15:", int(ids[10, 15]))

original = reconstruct_input(library)
# Squish: full RangeGeometry, including the original outer cells and dimensions.
np.savez_compressed("restored_input.npz", motif=original.motif,
                    widths=original.widths, heights=original.heights)
```

Pass the printed ID to `--start-token ID` and reuse that run's `--patches` archive to keep IDs consistent. A token identifies a patch, not a unique source position, and fixing it does not guarantee the requested output size is solvable. The TXT requires its matching ordered patch library; it does not embed patch contents.

For PNG libraries, `reconstruct_input()` returns the loaded `(H, W, C)` pixel array, including PNG loader normalization; it does not reproduce the original file's compression or palette encoding. For generic `extract_patches` arrays, it returns the original channels with a singleton channel added to 2D inputs. Periodic reconstruction crops the wrapped extension back to the original shape.

Older archives without source positions remain usable for generation. They print an informative message instead of writing a guessed matrix. Re-extract the original sample once to obtain source provenance; `reconstruct_input()` raises `ValueError` if it is absent. Python callers can inspect `library.source_grid` directly or use `save_input_grid(path, library)` without running a solver.

## Four solvers

All implementations live in `src/wfc/solvers.py`. `DEFAULT_SOLVER = "wfc_enhanced"` is shared by the CLI and Python pipeline.

| Solver | Implementation | Characteristics |
| --- | --- | --- |
| `wfc` / `WFCSolver` | Weighted-entropy observation with AC-3 propagation and explicit candidate-neighbor unions | Reference implementation with more work in Python loops |
| **`wfc_enhanced` / `WFCSolverEnhanced` (default)** | Same observation/propagation loop, using sparse matrix row unions and a single-candidate fast path | Moderate memory with reduced per-token iteration |
| `wfc_enhanced2` / `WFCSolverEnhanced2` | AC-4 with 32-bit support counters, updated when candidates are removed | Avoids repeated support calculations at the cost of more counter memory |
| `mrf` / `MRFSolver` | Greedy row-major sampling constrained by upper/left neighbors; weighted first cell, uniform subsequent choices | Simple sequential generation that can reach a dead end |

WFC solvers establish initial consistency and use weighted Shannon entropy to select cells. All four validate completed grids. Repeating a seed with the same solver, table, frequencies and settings is deterministic within the same software environment; different solvers need not produce the same grids or success rates. `InitialContradictionError`, a subclass of `ContradictionError`, identifies WFC failures before random observation, including an incompatible fixed start token. Other contradictions remain retryable because the solver has not proved that a different sequence of choices must fail.

## Artifacts and recovery

A generation creates `output-dir/generate_HxW_TIMESTAMP/` containing:

- `patches.npz`: ordered patches, frequencies, overlap and encoding metadata, plus optional source grid/reconstruction metadata.
- `input_grid.txt`: original input token positions and commented reconstruction metadata, when the library contains source provenance; saved before solver attempts.
- `compatibility.npz`: sparse matrices, library fingerprint and rule identity.
- `grids.npz`: successful `(B, H, W)` token grids, seeds and library fingerprint; present when at least one solve succeeds.
- `generation_time_log.csv` and `generation_summary.txt`: attempted seeds, statuses, times, solver, rule and decoder.
- `render_log.csv`: separate reconstruct/decode/render/export stages when output is enabled.
- Pixels: `images/image_seed*.png`.
- Geometry: `pattern_images/pattern_seed*.png` and `squish_patterns/pattern_seed*.npz`.

Successful grids are saved at the end of solving **before any output processing**. Partial successes survive attempt exhaustion or a later solver error. If decoding/rendering fails, fix the metadata or output issue and run `wfc render`; the solver is not retried. Rendering processes the full batch into `output-dir/render_TIMESTAMP/`. Each grid is reconstructed, decoded, rendered and exported before its arrays are released and the next grid is processed. Already exported outputs survive a later output failure. Interactive figures are retained until display; headless rendering does not accumulate reconstructed arrays.

Seeds must be unique within a grid batch because output filenames use the seed. Duplicate seeds are rejected before saving or rendering, and randomly selected generation seeds are resampled on collision. Empty, truncated, CRC-damaged and invalidly compressed NPZ archives are reported as input errors without a traceback.

Library fingerprints bind ordered patch bytes, shape, dtype and overlap. Frequencies and decoder metadata are excluded so weights or physical mappings can be changed without altering token meaning. Grid loading and compatibility reuse reject mismatched libraries. Tables additionally record rule name/version/parameters. Unsupported archive schema versions are rejected. Mapping keys in JSON metadata are strings.

Exit status: **0** for complete generation/render, **1** for attempt exhaustion or an initial contradiction, **2** for argument/input/I/O or output-stage errors. Unexpected solver implementation errors propagate. The default CLI is headless; `--show-plots` enables interactive viewing, with figures closed afterwards.

## Python API

```python
from wfc import (
    RangeOutputAdapter, RangeRule, WFCSolverEnhanced,
    build_compatibility, extract_sample,
)

library = extract_sample("samples/squish_patterns/layout_002.npz", patch_size=3)
table = build_compatibility(library, RangeRule())
grid = WFCSolverEnhanced(table).solve(4, 4, seed=0)  # Uniform weights.

output = RangeOutputAdapter()
encoded = output.reconstruct(library, grid)
geometry = output.decode(encoded, library.metadata)
output.render(geometry, seed=0, directory="preview")
output.export(geometry, seed=0, directory="preview")
```

For PNGs, use `extract_sample` or `extract_png`, `OverlapRule`, and `PixelOutputAdapter`. `extract_patches` extracts generic integer-array windows. To inspect squish encoding separately:

```python
from wfc import encode_squish, extract_squish, load_squish

sample = load_squish("samples/squish_patterns/layout_002.npz")
encoded, metadata = encode_squish(sample)  # Positive IDs everywhere; no masking yet.
library = extract_squish(sample, patch_size=(3, 4))  # Mask each patch, then count.
```

`save_patches` / `load_patches` handle portable libraries; `save_grids` / `load_grids` handle bound token grids. Python `generate(..., output=None)` saves grids only; pass an output adapter to visualize. `render_saved_grids(..., output=...)` renders an archive, while `render_grids` accepts an in-memory batch. Output adapters implement `export(decoded, seed, directory)` for one output at a time; the pipeline reuses the decoded value without decoding it a second time.

Python `generate(..., use_original_weight=False)` also defaults to uniform weights. Set `use_original_weight=True` to use `library.frequencies`. For direct solver calls, explicitly pass `WFCSolverEnhanced(table, library.frequencies)` to enable the same input weighting.

Python callers can pass `candidate_filter=RangeDiversityFilter(min_distinct_rows=8, min_distinct_cols=8, unique_motifs=True)` to `generate`. `GenerationResult.rejected` reports the number of complete candidates rejected by selection. A filter's `prepare(library, output_size)` validates the request and creates fresh per-run state, so reusing a filter object does not carry duplicate history into another batch. Custom filters implement `CandidateFilter` and return `CandidateAssessment(accepted, details)`; unexpected filter errors stop generation and preserve earlier accepted grids.

Custom adjacency rules implement `CompatibilityRule` in `wfc.compatibility`: `name`, positive integer `version`, JSON-compatible `parameters`, and `build(library)` returning reciprocal boolean `(K, K)` matrices in `[UP, RIGHT, DOWN, LEFT]` order. Pass the rule to `build_compatibility`; no solver changes are needed. Custom output interpretations implement `OutputAdapter` in `wfc.outputs`. Constraints without patches can use a bare `CompatibilityTable(matrices)` directly with a solver.

## Tests and benchmarks

```bash
python -m pytest -q
python -m pytest -q -m 'not integration'
python scripts/benchmark_wfc.py --output /tmp/wfc-benchmark.json
```

Integration tests use `samples/bitmaps/` and `samples/squish_patterns/layout_002.npz`, skipping those optional local assets when absent. Unit tests generate their own sample arrays. Coverage includes source validation, full original-input reconstruction and TXT/source-grid roundtrips, exact dimension encoding, wildcard normalization and frequency aggregation, geometric augmentation, top-left coordinates, compatibility oracles, all four solvers, portable roundtrips, grid/cache binding and output-failure recovery.

The benchmark defaults to the squish sample, extracts 3×3 patches, and runs each enhanced solver/grid-size combination in a fresh process with uniform weights, matching generation defaults. It records extraction/build time, solving/reconstruction, attempted seeds and peak RSS. Initial contradictions stop immediately and record a reason; contradictions after random choices try the next seed. Exit status is nonzero if a case has no success or exceeds the 1 GiB memory target. Results depend on the sample, machine and seed sequence.
