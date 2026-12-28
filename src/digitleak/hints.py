"""Known rewrites for steps that lose digits. A rewrite is only offered after it has been tried."""

import math
from collections.abc import Callable, Iterator

import numpy as np

from digitleak.trace import Step, Trace


def _rewrites(step: Step) -> Iterator[tuple[str, Callable, tuple, tuple]]:
    """Each formula, its function, and its inputs: as they were, and as they should have been."""
    operation = step.place.operation
    if operation == "log":
        how, values, exact = step.history[0]
        for one, x in ((0, 1), (1, 0)):
            if how == "add" and values[one] == 1:
                yield "np.log1p(x), for log(1 + x)", np.log1p, (values[x],), (exact[x],)
    if operation not in ("add", "subtract") or len(step.example) != 2:
        return
    a, b = step.example
    (how_a, from_a, exact_a), (how_b, from_b, exact_b) = step.history
    if operation == "add":
        if how_a == "sqrt" and b < 0:
            yield ROOT, _root, (from_a[0], -b), (exact_a[0], -b)
        if how_b == "sqrt" and a < 0:
            yield ROOT, _root, (from_b[0], -a), (exact_b[0], -a)
        return
    if how_a == "exp" and b == 1:
        yield "np.expm1(x), for exp(x) - 1", np.expm1, from_a, exact_a
    if how_b == "exp" and a == 1:
        yield "-np.expm1(x), for 1 - exp(x)", lambda x: -np.expm1(x), from_b, exact_b
    if how_b == "cos" and a == 1:
        yield "2 * np.sin(x / 2) ** 2, for 1 - cos(x)", lambda x: 2 * np.sin(x / 2) ** 2, from_b, exact_b
    if how_a == how_b == "sqrt":
        yield (
            "(p - q) / (sqrt(p) + sqrt(q)), for sqrt(p) - sqrt(q)",
            lambda p, q: (p - q) / (np.sqrt(p) + np.sqrt(q)), from_a + from_b, exact_a + exact_b,
        )  # fmt: skip
    elif how_a == "sqrt":
        yield ROOT, _root, (from_a[0], b), (exact_a[0], b)
    elif how_b == "sqrt":
        yield f"-{ROOT}, with the signs swapped", lambda p, q: -_root(p, q), (from_b[0], a), (exact_b[0], a)
    if how_a == how_b == "log":
        yield (
            "np.log1p((p - q) / q), for log(p) - log(q)",
            lambda p, q: np.log1p((p - q) / q), from_a + from_b, exact_a + exact_b,
        )  # fmt: skip
    p, q = _squared(how_a, from_a), _squared(how_b, from_b)
    if p and q:
        inputs = (from_a[0], from_b[0]), (exact_a[0], exact_b[0])
        yield "(p - q) * (p + q), for p**2 - q**2", lambda p, q: (p - q) * (p + q), *inputs


ROOT = "(p - q*q) / (sqrt(p) + q), for sqrt(p) - q"


def _root(p, q):
    return (p - q * q) / (np.sqrt(p) + q)


def _squared(how: str, values: tuple) -> bool:
    return how == "square" or (
        len(values) == 2 and values[1] == (2 if how == "power" else values[0] * (how == "multiply"))
    )


def _tried(step: Step, trace: Trace, exact_inputs: bool) -> str:
    """A rewrite that gives a good result for the numbers of the worst run."""
    for formula, function, values, exact in _rewrites(step):
        numbers = exact if exact_inputs else values
        if any(v is None for v in numbers):
            continue
        result = function(*(np.float64(float(v)) for v in numbers))
        if float(trace.exact.digits(result, step.target)) > max(10, step.digits_out + 3):
            return formula
    return ""


def advice(step: Step, trace: Trace) -> str:
    with np.errstate(all="ignore"):
        formula = _tried(step, trace, exact_inputs=False)
        if formula:
            return f"Use {formula}."
        formula = _tried(step, trace, exact_inputs=True)
        if formula:
            for other in sorted(trace.steps.values(), key=lambda s: s.order):
                first = _tried(other, trace, exact_inputs=False) if other.loss > 3 and other is not step else ""
                if first and other.order < step.order:
                    also = f"on line {other.place.line}, use {first}"
                    return f"Use {formula}. The input of that has too few digits as well: {also}."
    return _general(step)


def _general(step: Step) -> str:
    operation = step.place.operation
    if step.overflow:
        return "The result is too large for a float. Work with logarithms, or take out the largest value first."
    if operation not in ("add", "subtract") or not all(math.isfinite(v or 0) for v in step.example):
        return ""
    if step.feeds_itself and step.runs > 100:
        return f"Small rounding errors add up over the {step.runs} runs of this line. math.fsum avoids them."
    text = "The two numbers nearly cancel, and what is left is mostly their earlier rounding errors."
    hows = [entry[0] for entry in step.history]
    if operation == "subtract" and hows[0] == "np.mean" and hows[1] in ("power", "square", "multiply"):
        text += " For a variance, np.var subtracts the mean first and keeps the digits."
    return text
