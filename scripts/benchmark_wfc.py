"""Benchmark each solver/grid in a fresh process, including peak resident memory."""

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from wfc import (
    ContradictionError, InitialContradictionError, RULES,
    build_compatibility, extract_sample,
)
from wfc.solvers import SOLVERS


def worker(args):
    start = time.perf_counter()
    lib = extract_sample(args.sample, rule=args.rule, patch_size=args.patch_size)
    table = build_compatibility(lib, RULES[args.rule].rule_factory())
    build_seconds = time.perf_counter() - start
    solver = SOLVERS[args.worker](table)
    size = args.sizes[0]
    successful_seed = None
    stop_reason = None
    start = time.perf_counter()
    for seed in range(args.max_attempts):
        try:
            grid = solver.solve(size, size, seed=seed)
        except InitialContradictionError as exc:
            stop_reason = str(exc)
            break
        except ContradictionError:
            continue
        table.validate_grid(grid)
        output = RULES[args.rule].output_factory()
        output.decode(output.reconstruct(lib, grid), lib.metadata)
        successful_seed = seed
        break
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = rss / (1024**2 if sys.platform == "darwin" else 1024)
    return dict(
        solver=args.worker, weights="uniform", grid_size=[size, size], patch_size=lib.patch_size,
        pattern_count=lib.K, compatibility_entries=sum(m.nnz for m in table.matrices),
        compatibility_bytes=sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in table.matrices),
        load_and_build_seconds=build_seconds, solve_and_reconstruct_seconds=time.perf_counter() - start,
        attempts=seed + 1, contradictions=seed if successful_seed is not None else seed + 1,
        successful_seed=successful_seed, stop_reason=stop_reason, peak_rss_mib=peak_mib,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="samples/squish_patterns/layout_002.png")
    parser.add_argument("--rule", choices=RULES, default="squish-wildcard")
    parser.add_argument("--patch-size", type=int, default=3)
    parser.add_argument("--sizes", nargs="+", type=int, default=[2, 4, 8, 16])
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, default=["wfc_enhanced", "wfc_enhanced2"])
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=SOLVERS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_attempts < 1 or args.patch_size < (3 if args.rule == "squish-wildcard" else 1) or any(size < 1 for size in args.sizes):
        parser.error("sizes and max-attempts must be positive, and patch-size must be at least 3 for squish-wildcard (1 for overlap)")
    if args.worker:
        print(json.dumps(worker(args)))
        return 0
    results = []
    for name in args.solvers:
        for size in args.sizes:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", name, "--sample", args.sample, "--rule", args.rule, "--patch-size", str(args.patch_size), "--sizes", str(size), "--max-attempts", str(args.max_attempts)]
            process = subprocess.run(command, capture_output=True, text=True, check=True)
            result = json.loads(process.stdout)
            results.append(result)
            print(f"{name} {size}x{size}: seed={result['successful_seed']}, {result['solve_and_reconstruct_seconds']:.3f}s, {result['peak_rss_mib']:.1f} MiB", file=sys.stderr)
    text = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")
    return 0 if all(r["successful_seed"] is not None and r["peak_rss_mib"] < 1024 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
