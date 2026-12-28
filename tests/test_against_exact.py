"""Digitleak's exact results compared with fractions, which share no code with it."""

import itertools
import math
import random
from fractions import Fraction

import numpy as np
import pytest

from digitleak import check

FULL = -math.log10(2**-53)


def program(rng: random.Random, names: list[str], steps: int) -> str:
    """Random straight-line code that adds, subtracts, multiplies and divides."""
    known, lines = list(names), []
    for number in range(steps):
        a, b = rng.choice(known), rng.choice(known)
        operation = rng.choice(["+", "-", "*", "/", "-"])
        extra = rng.choice(["", "", f" {rng.choice('+-*')} {rng.randint(1, 9)}"])
        lines.append(f"    t{number} = ({a} {operation} {b}){extra}")
        known.append(f"t{number}")
    return f"def f({', '.join(names)}):\n" + "\n".join(lines) + f"\n    return {known[-1]}\n"


def correct_digits(value: float, exact: Fraction) -> float:
    error = abs(Fraction(value) - exact)
    if error == 0:
        return FULL
    if error >= abs(exact):
        return 0.0
    return min(FULL, -math.log10(error / abs(exact)))


@pytest.mark.parametrize("seed", range(300))
def test_random_programs(seed):
    rng = random.Random(seed)
    space = {}
    exec(program(rng, ["a", "b", "c"], rng.randint(2, 12)), space)  # noqa: S102
    base = rng.uniform(1, 10)
    inputs = [base, base * (1 + rng.uniform(-1, 1) * 10 ** -rng.randint(0, 12)), rng.uniform(-1e3, 1e3)]
    try:
        exact = space["f"](*map(Fraction, inputs))
        value = space["f"](*inputs)
    except ZeroDivisionError:
        return
    if exact == 0 or not 1e-300 < abs(exact) < 1e300:
        return
    report = check(space["f"], *inputs)
    assert report.result == value and type(report.result) is float
    assert report.exact == float(exact)
    assert report.digits == pytest.approx(correct_digits(value, exact), abs=1e-6)
    assert not report.notes
    if not report.ok and report.leaks:
        assert report.repaired > report.digits + 0.9


X = np.array([[0.1, 2.7, -3.3], [4.9, 0.7, 6.1]])
V = np.array([1e8 + 0.1, 1e-3, -1e8, 3.7])
ARRAY = {
    "sum": lambda x, v: np.sum(x, axis=1),
    "method sum": lambda x, v: v.sum(),
    "mean": lambda x, v: x.mean(axis=0, keepdims=True),
    "matmul": lambda x, v: x @ x.T,
    "dot": lambda x, v: np.dot(v, v),
    "einsum": lambda x, v: np.einsum("ij,kj->ik", x, x),
    "outer": lambda x, v: np.outer(v, v) - np.multiply.outer(v, v[::-1]),
    "cumsum": lambda x, v: np.cumsum(v),
    "diff": lambda x, v: np.diff(x, axis=1),
    "polyval": lambda x, v: np.polyval([1, -3.5, 2], x),
    "trapezoid": lambda x, v: np.trapezoid(v, dx=0.5),
    "convolve": lambda x, v: np.convolve(v, [0.5, 0.25]),
    "var": lambda x, v: np.var(x, axis=0, ddof=1),
    "reduce": lambda x, v: np.add.reduce(x, axis=0) * np.multiply.reduce(v),
    "accumulate": lambda x, v: np.multiply.accumulate(v),
    "stack": lambda x, v: np.concatenate([np.stack([v, v * 3]).ravel(), x[0] - x[1]]),
    "where": lambda x, v: np.where(x > 1, x - 0.5, 0.0),
    "index": lambda x, v: x[1, ::2] / x[0, [2, 0]],
    "mask": lambda x, v: x[x > 0.5] * 3.3,
    "clip": lambda x, v: np.clip(x, -1.0, 2.0) * 0.3,
    "median": lambda x, v: np.median(x) + np.median(v),
    "sort": lambda x, v: np.sort(x, axis=1)[:, ::-1] * v[1],
    "max": lambda x, v: x.max(axis=1) - x.min(),
    "solve": lambda x, v: np.linalg.solve(x[:, :2], x[:, 2]),
    "det": lambda x, v: np.linalg.det(x[:, 1:]),
    "float32": lambda x, v: x.astype(np.float32) * np.float32(0.1),
    "average": lambda x, v: np.average(v, weights=[1.0, 2.0, 3.0, 4.0]),
    "tile": lambda x, v: np.tile(v, 2).reshape(2, -1).T[1:3] - v[0],
}


def written_out(x, v):
    """The same calculations with fractions and plain Python."""
    columns, n = list(zip(*x, strict=True)), len(v)
    middle = lambda s: (sorted(s)[(len(s) - 1) // 2] + sorted(s)[len(s) // 2]) / 2  # noqa: E731
    flat = [e for row in x for e in row]
    f32 = lambda e: Fraction(float(np.float32(float(e))))  # noqa: E731, F841
    det = lambda a, b, c, d: a * d - b * c  # noqa: E731
    main = det(x[0][0], x[0][1], x[1][0], x[1][1])
    return {
        "sum": [sum(r) for r in x],
        "method sum": sum(v),
        "mean": [[sum(c) / 2 for c in columns]],
        "matmul": [[sum(a * b for a, b in zip(r, s, strict=True)) for s in x] for r in x],
        "dot": sum(e * e for e in v),
        "einsum": [[sum(a * b for a, b in zip(r, s, strict=True)) for s in x] for r in x],
        "outer": [[a * b - a * c for b, c in zip(v, v[::-1], strict=True)] for a in v],
        "cumsum": [sum(v[: i + 1]) for i in range(n)],
        "diff": [[b - a for a, b in itertools.pairwise(r)] for r in x],
        "polyval": [[e * e - Fraction(7, 2) * e + 2 for e in r] for r in x],
        "trapezoid": sum((a + b) / 4 for a, b in itertools.pairwise(v)),
        "convolve": [(v[i] / 2 if i < n else 0) + (v[i - 1] / 4 if i else 0) for i in range(n + 1)],
        "var": [(a - b) ** 2 / 2 for a, b in columns],
        "reduce": [sum(c) * math.prod(v) for c in columns],
        "accumulate": [math.prod(v[: i + 1]) for i in range(n)],
        "stack": [*v, *(e * 3 for e in v), *(a - b for a, b in columns)],
        "where": [[e - Fraction(1, 2) if e > 1 else 0 for e in r] for r in x],
        "index": [x[1][0] / x[0][2], x[1][2] / x[0][0]],
        "mask": [e * Fraction(3.3) for e in flat if e > 0.5],
        "clip": [[min(max(e, -1), 2) * Fraction(0.3) for e in r] for r in x],
        "median": middle(flat) + middle(v),
        "sort": [[e * v[1] for e in sorted(r, reverse=True)] for r in x],
        "max": [max(r) - min(flat) for r in x],
        "solve": [det(x[0][2], x[0][1], x[1][2], x[1][1]) / main, det(x[0][0], x[0][2], x[1][0], x[1][2]) / main],
        "det": det(x[0][1], x[0][2], x[1][1], x[1][2]),
        "float32": [[e * Fraction(float(np.float32(0.1))) for e in r] for r in x],
        "average": sum(e * w for e, w in zip(v, (1, 2, 3, 4), strict=True)) / 10,
        "tile": [[v[1] - v[0]] * 2, [v[2] - v[0]] * 2],
    }


@pytest.mark.parametrize("name", ARRAY)
def test_array_functions(name):
    exact = written_out([[Fraction(e) for e in row] for row in X.tolist()], [Fraction(e) for e in V.tolist()])[name]
    report = check(ARRAY[name], X, V)
    assert not report.notes, report.notes
    kind = np.asarray(report.result).dtype
    assert np.array_equal(report.exact, np.array(exact, dtype=object).astype(float).astype(kind))
    assert np.array_equal(report.result, ARRAY[name](X, V))


ONE = {
    "sqrt": (0, 50), "cbrt": (-50, 50), "exp": (-20, 20), "exp2": (-20, 20), "expm1": (-5, 5), "log": (2, 50),
    "log2": (3, 50), "log10": (3, 50), "log1p": (-0.5, 5), "sin": (0.1, 3), "cos": (0, 1.5), "tan": (0.1, 1.5),
    "arcsin": (-1, 1), "arccos": (-1, 0.9), "arctan": (-9, 9), "sinh": (-9, 9), "cosh": (-9, 9), "tanh": (-9, 9),
    "arcsinh": (-9, 9), "arccosh": (1.1, 9), "arctanh": (-0.9, 0.9), "square": (-9, 9), "reciprocal": (1, 9),
    "deg2rad": (-90, 90), "rad2deg": (-9, 9), "sign": (-9, 9), "floor": (-9, 9), "ceil": (-9, 9), "trunc": (-9, 9),
    "rint": (-9, 9), "negative": (-9, 9), "absolute": (-9, 9), "fabs": (-9, 9),
}  # fmt: skip
TWO = ["add", "subtract", "multiply", "divide", "power", "float_power", "arctan2", "hypot", "logaddexp", "maximum",
       "minimum", "fmax", "fmin", "copysign", "floor_divide", "remainder", "fmod"]  # fmt: skip


@pytest.mark.parametrize("name", [*ONE, *TWO])
def test_each_function_agrees_with_numpy(name):
    """One call has only one rounding, so the exact twin has to agree almost fully."""
    rng = np.random.default_rng(3)
    function = getattr(np, name)
    if name in ONE:
        report = check(lambda x: function(x), rng.uniform(*ONE[name], 200))
    else:
        report = check(lambda x, y: function(x, y), rng.uniform(1, 9, 200), rng.uniform(-3, 7, 200))
    assert not report.notes
    assert report.digits > 14.5


@pytest.mark.parametrize("name", ["sqrt", "exp", "log", "sin", "atan", "expm1", "lgamma", "erf", "erfc", "gamma"])
def test_the_math_module(name):
    report = check(lambda x: getattr(math, name)(x) * 1.0, 5.5)
    assert report.digits > 14.5 and type(report.result) is float


SPECIAL = [0.0, 1.0, -1.0, 2.5, math.inf, -math.inf, math.nan]


@pytest.mark.parametrize("name", [*ONE, *TWO])
def test_infinity_and_nan(name):
    function = getattr(np, name)
    with np.errstate(all="ignore"):
        for a in SPECIAL:
            for b in SPECIAL if name in TWO else [None]:
                if name == "copysign" and b != b:
                    continue  # nan has no sign worth comparing
                inputs = (a,) if b is None else (a, b)
                report = check(lambda *v, function=function: function(*v), *map(np.float64, inputs))
                assert report.digits > 14.5, (inputs, report.result, report.exact)
