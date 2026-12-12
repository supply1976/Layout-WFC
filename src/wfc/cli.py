"""Command-line interface for PNG and encoded range-pattern synthesis."""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

from .compatibility import CompatibilityTable
from .patterns import PatternLibrary
from .pipeline import generate
from .solvers import DEFAULT_SOLVER, SOLVERS


def _one_or_two(parser, values, name):
    if values is None:
        return None
    if len(values) not in (1, 2):
        parser.error(f"{name} takes one or two integers")
    return (values[0], values[0]) if len(values) == 1 else tuple(values)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Overlapping PNG and range-pattern WFC", allow_abbrev=False
    )
    parser.add_argument("--input-mode", choices=("png", "patterns"), required=True)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compatibility", type=Path, help="Previously saved versioned compatibility.npz")
    parser.add_argument("--pattern-rank", help="NPZ rank; patterns mode default: 3x3_complete")
    parser.add_argument("--patch-size", type=int, nargs="+", help="PNG patch size: N or Ny Nx; default 3")
    parser.add_argument("--overlap", type=int, nargs="+", help="PNG overlap: N or Oy Ox; default patch size minus one")
    parser.add_argument("--periodic-input", action="store_true")
    parser.add_argument("--augment-rot-reflect", action="store_true")
    parser.add_argument(
        "--output-size", type=int, nargs=2, default=(2, 2), metavar=("H", "W"),
        help="Output pattern-cell grid dimensions (default: 2 2)",
    )
    parser.add_argument(
        "--solver", choices=SOLVERS, default=DEFAULT_SOLVER,
        help=f"Solver algorithm (default: {DEFAULT_SOLVER})",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--start-token", type=int, help="Pin token at the top-left cell")
    parser.add_argument("--num-outputs", type=int, default=1)
    parser.add_argument("--max-attempts", type=int, help="Total attempt budget; default 1000 times num-outputs")
    parser.add_argument("--show-plots", action="store_true")
    args = parser.parse_args(argv)
    args.patch_size = _one_or_two(parser, args.patch_size, "--patch-size")
    args.overlap = _one_or_two(parser, args.overlap, "--overlap")
    if args.input_mode == "patterns":
        if (
            args.patch_size is not None or args.overlap is not None
            or args.periodic_input or args.augment_rot_reflect
        ):
            parser.error(
                "--patch-size, --overlap, --periodic-input and "
                "--augment-rot-reflect apply only to png mode"
            )
        args.pattern_rank = args.pattern_rank or "3x3_complete"
    elif args.pattern_rank is not None:
        parser.error("--pattern-rank applies only to patterns mode")
    positive_options = (
        ("--output-size", args.output_size),
        ("--num-outputs", [args.num_outputs]),
        ("--max-attempts", [args.max_attempts] if args.max_attempts is not None else []),
    )
    for name, values in positive_options:
        if any(v < 1 for v in values):
            parser.error(f"{name} must be positive")
    if args.seed is not None and not 0 <= args.seed <= 2**63 - 1:
        parser.error("--seed must be between 0 and 2**63-1")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.input_mode == "png":
            library = PatternLibrary.from_png(
                args.input_file, patch_size=args.patch_size or 3,
                overlap=args.overlap, periodic_input=args.periodic_input,
                augment_rot_reflect=args.augment_rot_reflect,
            )
            label = "png"
        else:
            library = PatternLibrary.from_npz(args.input_file, args.pattern_rank)
            # Rank keys come from the archive; they must not become path traversal.
            label = args.pattern_rank.replace("/", "_").replace("\\", "_")
            if label in (".", ".."):
                label = "patterns"
        # Validate solver arguments before building or writing large artifacts.
        if args.start_token is not None and not 0 <= args.start_token < library.K:
            raise ValueError(f"--start-token must be in [0, {library.K})")
        budget = args.max_attempts if args.max_attempts is not None else 1000 * args.num_outputs
        if args.seed is not None and args.seed + budget - 1 > 2**63 - 1:
            raise ValueError("seed plus attempt budget must fit in a signed 64-bit integer")
        started = time.perf_counter()
        compatibility = (
            CompatibilityTable.load(args.compatibility, library)
            if args.compatibility else CompatibilityTable.build(library)
        )
        print(f"{library.K} patterns; compatibility ready in {time.perf_counter() - started:.3f}s")
        if not args.show_plots:
            import matplotlib

            matplotlib.use("Agg")
        H, W = args.output_size
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run_dir = args.output_dir / label / f"{H}x{W}_{timestamp}"
        result = generate(
            library, compatibility, run_dir, solver_name=args.solver,
            output_size=args.output_size, num_outputs=args.num_outputs,
            seed=args.seed, start_token=args.start_token,
            max_attempts=args.max_attempts, show_plots=args.show_plots,
        )
        return 0 if result.complete else 1
    except (ValueError, OSError) as exc:
        print(f"wfc: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
