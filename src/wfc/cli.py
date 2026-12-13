"""Compose input sources, compatibility rules, solvers, and output adapters."""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

from .applications.range_patterns import RangeOutputAdapter, RangeRule
from .applications.diversity import RangeDiversityFilter
from .compatibility import CompatibilityTable, OverlapRule, build_compatibility
from .outputs import PixelOutputAdapter
from .pipeline import OutputError, generate, render_saved_grids
from .solvers import DEFAULT_SOLVER, SOLVERS
from .sources import extract_sample, load_patches

RULES = {"overlap": OverlapRule, "range": RangeRule}
DECODERS = {"pixels": PixelOutputAdapter, "range": RangeOutputAdapter}


def resolve_decoder(name, library):
    if name == "auto":
        name = library.metadata.get("encoding")
        if not isinstance(name, str) or name not in DECODERS:
            raise ValueError("unknown or missing encoding metadata; specify --decoder pixels|range or use --grid-only")
    if not isinstance(name, str) or name not in DECODERS:
        raise ValueError(f"unknown decoder {name!r}")
    return DECODERS[name]()


def _one_or_two(parser, values, name):
    if values is None:
        return None
    if len(values) not in (1, 2):
        parser.error(f"{name} takes one or two integers")
    return (values[0], values[0]) if len(values) == 1 else tuple(values)


def _boolean(value):
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    raise argparse.ArgumentTypeError("expected True or False")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Patch-based WFC generation and rendering", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="Generate token grids, optionally followed by visualization", allow_abbrev=False)
    source = gen.add_mutually_exclusive_group(required=True)
    source.add_argument("--sample", type=Path, help="PNG or squish NPZ (motif, widths, heights) to extract patches from")
    source.add_argument("--patches", type=Path, help="Pre-extracted patches NPZ")
    gen.add_argument("--rule", choices=RULES, help="Compatibility rule (default: overlap, or the loaded table's rule)")
    gen.add_argument("--compatibility", type=Path, help="Load a saved compatibility table instead of building one")
    gen.add_argument("--patch-size", type=int, nargs="+", help="Sample patch size: N or Ny Nx (default: 3)")
    gen.add_argument("--overlap", type=int, nargs="+", help="Override patch overlap: N or Oy Ox (default: saved layout or N-1)")
    gen.add_argument("--periodic-input", action="store_true")
    gen.add_argument("--augment-rot-reflect", action="store_true")
    gen.add_argument("--output-size", type=int, nargs=2, default=(2, 2), metavar=("H", "W"), help="Token grid dimensions (default: 2 2)")
    gen.add_argument("--solver", choices=SOLVERS, default=DEFAULT_SOLVER, help=f"Solver (default: {DEFAULT_SOLVER})")
    gen.add_argument(
        "--use-original-weight", type=_boolean, nargs="?", const=True, default=False,
        metavar="{True,False}",
        help="Use original patch frequencies instead of uniform weights (default: False; flag alone means True)",
    )
    gen.add_argument("--seed", type=int)
    gen.add_argument("--start-token", type=int, help="Pin a 0-based token at the top-left cell; see input_grid.txt for source positions")
    gen.add_argument("--num-outputs", type=int, default=1)
    gen.add_argument("--max-attempts", type=int, help="Total attempt budget (default: 1000 times num-outputs)")
    gen.add_argument("--min-distinct-rows", type=int, help="Squish: accept motifs with at least this many different rows")
    gen.add_argument("--min-distinct-cols", type=int, help="Squish: accept motifs with at least this many different columns")
    gen.add_argument("--unique-motifs", action="store_true", help="Squish: reject exact motif duplicates within this batch")
    gen.add_argument("--grid-only", action="store_true", help="Save grids, patches, and table without output decoding or plotting")
    render = commands.add_parser("render", help="Reconstruct and visualize saved token grids without solving", allow_abbrev=False)
    render.add_argument("--grids", type=Path, required=True)
    render.add_argument("--patches", type=Path, required=True)
    for command in (gen, render):
        command.add_argument("--decoder", choices=("auto", *DECODERS), default="auto", help="Output interpretation (default: auto from patch metadata)")
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--show-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "generate":
        args.patch_size = _one_or_two(parser, args.patch_size, "--patch-size")
        args.overlap = _one_or_two(parser, args.overlap, "--overlap")
        if args.patches is not None and (
            args.patch_size is not None or args.periodic_input or args.augment_rot_reflect
        ):
            parser.error("--patch-size, --periodic-input and --augment-rot-reflect require --sample")
        if any(n < 1 for n in args.output_size) or args.num_outputs < 1:
            parser.error("output-size and num-outputs must be positive")
        if args.max_attempts is not None and args.max_attempts < 1:
            parser.error("--max-attempts must be positive")
        if any(n is not None and n < 1 for n in (args.min_distinct_rows, args.min_distinct_cols)):
            parser.error("--min-distinct-rows and --min-distinct-cols must be positive")
        if args.seed is not None and not 0 <= args.seed <= 2**63 - 1:
            parser.error("--seed must be between 0 and 2**63-1")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        if args.command == "render":
            library = load_patches(args.patches)
            output = resolve_decoder(args.decoder, library)
            if not args.show_plots:
                import matplotlib
                matplotlib.use("Agg")
            directory = render_saved_grids(
                args.grids, library, args.output_dir / f"render_{timestamp}",
                output=output, show_plots=args.show_plots,
            )
            print(f"Rendered saved grids to {directory}")
            return 0
        if args.sample is not None:
            library = extract_sample(
                args.sample, patch_size=args.patch_size or 3, overlap=args.overlap,
                periodic_input=args.periodic_input, augment_rot_reflect=args.augment_rot_reflect,
            )
        else:
            library = load_patches(args.patches, overlap=args.overlap)
        if args.start_token is not None and not 0 <= args.start_token < library.K:
            raise ValueError(f"--start-token must be in [0, {library.K})")
        budget = args.max_attempts if args.max_attempts is not None else 1000 * args.num_outputs
        if args.seed is not None and args.seed + budget - 1 > 2**63 - 1:
            raise ValueError("seed plus attempt budget must fit in a signed 64-bit integer")
        output = None if args.grid_only else resolve_decoder(args.decoder, library)
        candidate_filter = None
        if args.min_distinct_rows is not None or args.min_distinct_cols is not None or args.unique_motifs:
            if library.metadata.get("encoding") != "range":
                raise ValueError("motif diversity options require squish/range patches")
            candidate_filter = RangeDiversityFilter(
                min_distinct_rows=args.min_distinct_rows or 1,
                min_distinct_cols=args.min_distinct_cols or 1,
                unique_motifs=args.unique_motifs,
            )
        started = time.perf_counter()
        if args.compatibility:
            expected_rule = RULES[args.rule]() if args.rule else None
            table = CompatibilityTable.load(args.compatibility, library, expected_rule)
        else:
            table = build_compatibility(library, RULES[args.rule or "overlap"]())
        print(f"{library.K} patches; rule={table.rule_name}; table ready in {time.perf_counter() - started:.3f}s")
        if output is not None and not args.show_plots:
            import matplotlib
            matplotlib.use("Agg")
        H, W = args.output_size
        result = generate(
            library, table, args.output_dir / f"generate_{H}x{W}_{timestamp}", output=output,
            solver_name=args.solver, output_size=args.output_size, num_outputs=args.num_outputs,
            seed=args.seed, start_token=args.start_token, max_attempts=args.max_attempts,
            use_original_weight=args.use_original_weight, show_plots=args.show_plots,
            candidate_filter=candidate_filter,
        )
        return 0 if result.complete else 1
    except (ValueError, OSError, OutputError) as exc:
        print(f"wfc: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
