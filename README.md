# Layout-WFC

Wave Function Collapse with PNG samples and PNG outputs. Traditional pixel overlap is the default. Applications can register their own input preparation, compatibility rule, and decoder while sharing patch extraction, solvers, and PNG rendering/saving.

## Install and run

Requires Python 3.10 or newer.

```bash
python -m pip install -e '.[test]'
wfc generate --help
```

Without installing, use `PYTHONPATH=src python -m wfc` from the repository root.

```bash
# Standard pixel overlap WFC.
wfc generate --sample samples/bitmaps/Maze.png \
  --patch-size 3 --periodic-input --augment-rot-reflect \
  --output-size 32 32 --seed 0 --max-attempts 20 --output-dir outputs

# A Squish PNG can also be used as an ordinary binary image.
wfc generate --sample samples/squish_patterns/layout_002.png \
  --rule overlap --output-size 16 16 --seed 0 --output-dir outputs

# Explicitly enable geometry constraints and geometry metadata in the output.
wfc generate --sample samples/squish_patterns/layout_002.png \
  --rule squish-wildcard --patch-size 3 --augment-rot-reflect \
  --output-size 16 16 --seed 0 --max-attempts 20 --output-dir outputs
```

Each run writes `outputs/generate_PATCH_HxW/DATE_ID/images/image_seedSEED.png`, where `DATE_ID` uses `%Y%m%d-%H%M%S`. Square patches use a single size (for example, `generate_3_16x16/20261216-173000`); rectangular patches use `NyxNx` (for example, `generate_3x4_16x16/20261216-173000`). Results are saved individually before the next solver attempt. Earlier PNGs survive later contradictions, output errors, or exhausted attempt budgets. Progress, timing, settings, and errors are reported on the console; generation creates no NPZ, TXT, CSV, or cache files.

| Input / rule | Preparation | Output |
| --- | --- | --- |
| Any supported PNG; omitted rule or `overlap` | Pixel channels only; geometry metadata is ignored, including malformed JSON | PNG without geometry metadata |
| Binary PNG with `squish-geometry` v1 metadata; `squish-wildcard` | Motif and exact dimension IDs | 1-bit motif PNG with generated widths/heights |

PNG input supports 8-bit grayscale, RGB and RGBA; bilevel, palette and grayscale-alpha images are normalized. Alpha is preserved except for 1-bit PNGs, whose transparency information is ignored in both modes. Binary grayscale outputs containing only black/white pixels are saved as 1-bit PNGs without transparency.

## Architecture

```mermaid
flowchart LR
    A[PNG sample] --> B[Selected rule's input preparation]
    B --> C[Patch extraction / transforms / deduplication]
    C --> D[PatternLibrary]
    D --> E[CompatibilityRule]
    E --> F[CompatibilityTable]
    F --> G[Shared solver]
    D -->|optional occurrence weights| G
    G --> H[Integer token grid]
    H --> I[Output adapter: reconstruct / decode]
    D --> I
    I --> J[DecodedImage: pixels + optional PNG metadata]
    J --> K[Shared PNG writer / display]
```

`wfc.modes.RULES` registers a `RuleSpec(extract, rule_factory, output_factory, encoding)`. The CLI selects the entry before preparing the sample. Extraction supplies an integer `PatternLibrary`; rules build four reciprocal sparse adjacency matrices. Solvers only see the table and optional frequencies. The solver implementations have no PNG, Squish, metadata, or geometry branches.

`PixelOutputAdapter` and `SquishOutputAdapter` reconstruct/decode their respective channels into `DecodedImage`. Both inherit the same PNG writer and optional interactive display. Each PNG is saved before display or generation of another candidate. Custom applications can reuse `PNGOutputAdapter` and register another `RuleSpec`. For programmatic tables without a registered rule, pass an explicit output adapter to `generate`, or call a solver directly for in-memory grids.

## Squish PNG schema

The PNG has one pixel per Squish cell. Its `wfc_geometry` text entry contains JSON:

```json
{
  "schema": "squish-geometry",
  "version": 1,
  "unit": "nm",
  "origin": "top-left",
  "widths": [0, 10, 20, 0],
  "heights": [0, 15, 0]
}
```

This example accompanies a 4-column, 3-row binary PNG. Rows advance downwards and columns to the right. Supported Squish pixels are bilevel PNG or 8-bit grayscale using 0/255 (also 0/1). Black means space; white means shape. RGB/RGBA and nonbinary grayscale are rejected in Squish mode.

Vector lengths must match the pixel grid. Dimensions must be finite, nonnegative numbers; only the first/last entry of each vector may be zero. **Zero means dynamic/unspecified**, not a physical zero-size cell. All interior dimensions must be strictly positive. Unsupported schema versions, units, origins, and missing or invalid metadata fail before generation. `overlap` does not inspect this schema.

Encoding produces `[motif, height_id, width_id]` integer channels. Sorted unique positive dimensions receive IDs starting at 1; zero is reserved for unspecified dimensions. Dimension values are represented as float64 and compared exactly without quantization. Quarter-turn augmentation uses a shared dimension dictionary to swap axes correctly.

For each patch, the first/last rows of the height channel and first/last columns of the width channel are masked to 0. The binary motif remains intact. Deduplication and frequency counting happen after masking. `squish-wildcard` requires patches at least 3×3 and maximum overlap `(Ny-1, Nx-1)`. Motif overlaps must match exactly; dimension IDs must agree wherever both patches specify them. The existing sparse signature algorithm relies on positive interior IDs.

Reconstruction validates all specified dimensions and retains the **complete motif**, including its outer context. Decoding writes 0 for each outer dimension and positive physical dimensions inside. Output metadata is rebuilt from the generated result, not copied from the source vectors. Generated PNGs can be used as new samples, subject to patch-size requirements.

`utility/squish_png_gds.py png2gds` converts the full motif, including its outer rows/columns. Each zero outer dimension uses a **50 nm halo size** in the GDS; positive dimensions are used exactly. Empty motif cells remain empty but still occupy their assigned space. This substitution applies only during GDS export: the source PNG and its metadata remain unchanged. Zero interior dimensions remain invalid.

`--periodic-input` wraps input windows only; output boundaries remain open. Squish samples with any zero outer dimensions cannot be wrapped, because those unspecified dimensions would enter patch interiors. Such combinations are rejected explicitly. All-positive Squish samples still support periodic extraction. Rotation/reflection augmentation supports zero-bordered samples.

## Generation options

| Option | Meaning / default |
| --- | --- |
| `--sample PNG` | Required source sample |
| `--rule overlap\|squish-wildcard` | `overlap`; metadata never switches rules automatically |
| `--patch-size N` / `Ny Nx` | Default 3 |
| `--overlap N` / `Oy Ox` | Default patch size minus 1; Squish requires this maximum |
| `--output-size H W` | Token grid dimensions; default 2×2 |
| `--solver` | `wfc_enhanced`; also `wfc`, `wfc_enhanced2`, `mrf` |
| `--use-original-weight [True\|False]` | Default False: uniform token weights; True uses extraction frequencies |
| `--periodic-input`, `--augment-rot-reflect` | Sample extraction options |
| `--seed`, `--start-token` | Reproducible initial seed; optional 0-based token pinned at top-left |
| `--num-outputs`, `--max-attempts` | Defaults 1 and 1000×requested outputs |
| `--min-distinct-rows`, `--min-distinct-cols`, `--unique-motifs` | Optional Squish diversity acceptance criteria |
| `--output-dir`, `--show-plots` | Required output root; optional interactive motif display |

Output size counts tokens, not PNG pixels. For patch size `(Ny, Nx)` and overlap `(Oy, Ox)`, PNG dimensions are:

```text
height = Ny + (H - 1) * (Ny - Oy)
width  = Nx + (W - 1) * (Nx - Ox)
```

Both modes therefore produce **(H+2)×(W+2)** pixels for 3×3 patches with maximum overlap. Squish now includes the dynamic outer border in that PNG.

The default solver uses AC-3 with sparse support unions; `wfc` is the reference implementation, `wfc_enhanced2` uses AC-4 support counters, and `mrf` samples greedily in row-major order. All validate their completed token grids. MRF applies optional weights only to its first cell. Uniform token weights do not imply uniformly distributed geometries.

Explicit seeds increment for each attempt. Random seeds are reported and are unique within a batch. Contradictions following random choices retry; initial propagation or pinned-start contradictions stop immediately because changing the seed cannot help. Diversity rejections consume attempts and do not change patches, constraints, or sampling weights. Unexpected errors and output failures stop generation.

Diversity counts and duplicate comparison use the interior binary motif, excluding the outer context. Different physical dimensions with an identical motif count as duplicates. These criteria limit repetition; they do not guarantee semantic shape quality or design-rule compliance. Larger patches may prevent recombination entirely; start with size 3 and appropriate augmentation.

Exit status: 0 for all requested PNGs, 1 for attempt exhaustion or initial contradiction, 2 for input/argument/I/O/output errors.

## Python API

```python
from wfc import RULES, build_compatibility, extract_sample, generate, reconstruct_input

rule = "squish-wildcard"
library = extract_sample("samples/squish_patterns/layout_002.png", rule=rule, patch_size=3)
table = build_compatibility(library, RULES[rule].rule_factory())
result = generate(library, table, "generated", output_size=(8, 8), seed=0, max_attempts=20)

# Source provenance and grids remain available in memory.
original = reconstruct_input(library)  # SquishGeometry, including original boundaries
start_token = int(library.source_grid[10, 15])
```

`load_squish` reads a geometry PNG into `SquishGeometry(motif, heights, widths)`. `encode_squish` returns the three-channel array and dimension mappings; `decode_squish` reconstructs full geometry from a reconstructed encoded array. `extract_squish` accepts an in-memory geometry. `reconstruct_input` restores original source dimensions, including known positive boundaries that patch masking discarded.

`render_grids(library, grids, seeds, directory, output=adapter)` saves an in-memory grid batch without solving again. `adapter.decode` returns `DecodedImage`; `adapter.export` writes it with the shared writer. `adapter.render` only provides optional interactive display. Geometry bounding boxes and physical previews omit dynamic outer rows/columns rather than assigning them sizes.

## Preview and verification

```bash
python scripts/plot_patterns.py samples/squish_patterns/layout_002.png --output-dir previews
python scripts/benchmark_wfc.py --sizes 2 4 8 16
python -m pytest -q
```

Preview PNGs show known physical geometry beside the full motif and are separate from canonical generated samples. The benchmark defaults to Squish PNG, runs each solver/grid case in a fresh process, and reports timing/memory as JSON on stdout (or its explicitly requested report file). Use `--rule overlap --sample ...` to benchmark pixels.

Tests cover both modes, schema validation, wildcard compatibility against a pairwise oracle, full PNG roundtrips, source reconstruction, all solvers, augmentation, diversity, retry policy, shared output, and preservation of earlier PNGs on failure. Local sample integration tests skip when optional samples are absent.

## Migration from 0.3

The package is now `layout-wfc`; the Python module and executable remain `wfc`. `range` and its `Range*` names have been replaced by `squish-wildcard`, `SquishWildcardRule`, `SquishGeometry`, `SquishOutputAdapter`, and `SquishDiversityFilter`. No legacy aliases are retained.

NPZ sample/library/grid/table read/write APIs, `--patches`, `--compatibility`, `--grid-only`, `--decoder`, and the archive-based `render` command have been removed. Regenerate from PNG samples. Output is PNG-only; generated Squish PNGs include the formerly cropped context border. Solvers and in-memory grid APIs remain available.
