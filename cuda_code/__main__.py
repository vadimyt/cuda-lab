"""`python -m cuda_code generate|check`: keep kernels/*.py in sync with kernels/*.cu.

    generate   write missing/stale bindings, remove ones whose .cu is gone
    check      list missing/stale bindings, exit 1 if any (for CI / pre-commit)
"""

import argparse
import sys
from pathlib import Path

from cuda_code.codegen import find_bindings, orphaned
from cuda_code.cu_parser import KernelParseError


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m cuda_code", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", nargs="?", choices=["generate", "check"], default="generate")
    parser.add_argument("--dir", type=Path, default=Path("kernels"), help="kernels directory (default: kernels)")
    args = parser.parse_args()

    if not args.dir.is_dir():
        parser.error(f"{args.dir} is not a directory")
    try:
        return generate(args.dir) if args.command == "generate" else check(args.dir)
    except KernelParseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def generate(kernels_dir: Path) -> int:
    for binding in find_bindings(kernels_dir):
        status = binding.status()
        if status == "ok":
            print(f"  unchanged  {binding.py_path}")
            continue
        binding.py_path.write_text(binding.render(), encoding="utf-8", newline="\n")
        print(f"  {'created' if status == 'missing' else 'updated':9}  {binding.py_path}")
    for py in orphaned(kernels_dir):
        py.unlink()
        print(f"  removed    {py}")
    return 0


def check(kernels_dir: Path) -> int:
    problems = [f"  {b.status():9}  {b.py_path}" for b in find_bindings(kernels_dir) if b.status() != "ok"]
    problems += [f"  orphaned   {py}" for py in orphaned(kernels_dir)]
    if problems:
        print("Kernel bindings out of date (run `python -m cuda_code generate`):", *problems, sep="\n")
        return 1
    print("Kernel bindings up to date.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
