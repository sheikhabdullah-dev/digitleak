"""The command line: digitleak FILE FUNCTION [ARGUMENT ...]"""

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

import digitleak


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or not path.is_file():
        print(f"digitleak: {path} is not a Python file", file=sys.stderr)
        raise SystemExit(2)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.resolve().parent))
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="digitleak",
        description="Count the correct digits of a function's result and show the line that loses them.",
        epilog="example: digitleak stats.py variance 'np.array([1e8, 1e8 + 1, 1e8 + 2])'",
    )
    parser.add_argument("file", type=Path, help="Python file with the function; it is run, as with python FILE")
    parser.add_argument("function")
    parser.add_argument("argument", nargs="*", help="Python expression; np and math can be used")
    parser.add_argument("--digits", type=float, help="correct digits wanted (default: 10, or 4 for float32)")
    parser.add_argument("--near-zero", type=float, default=0.0, metavar="ERROR", help="an error that never matters")
    parser.add_argument("--version", action="version", version=digitleak.__version__)
    options = parser.parse_args(arguments)
    try:
        function = getattr(_load(options.file), options.function)
    except AttributeError:
        print(f"digitleak: {options.file} has no function {options.function}", file=sys.stderr)
        return 2
    names = {"np": np, "math": math}
    values = []
    for text in options.argument:
        try:
            values.append(eval(text, names))  # noqa: S307
        except Exception as error:
            print(f"digitleak: cannot read the argument {text!r}: {error}", file=sys.stderr)
            return 2
    report = digitleak.check(function, *values, digits=options.digits, near_zero=options.near_zero)
    print(report)
    return 0 if report.ok else 1
