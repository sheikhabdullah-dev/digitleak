"""Run a function next to its exact twin and find the steps that cost it its digits."""

import math
import warnings
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from digitleak.exact import FULL, Exact
from digitleak.hints import advice
from digitleak.patch import patched
from digitleak.trace import Step, Trace, same_path
from digitleak.traced import Item, is_traced, item_of, state, trace_value

START, MOST = 50, 3200  # digits of the exact twin
CANDIDATES = 60


class AccuracyError(AssertionError):
    """The result has fewer correct digits than asked for."""


@dataclass
class Report:
    name: str
    result: object  # what the function returned, with ordinary floats
    exact: object  # the same with every step done exactly, rounded once at the end
    digits: float | None  # correct digits of the worst number in the result; None if it could not be followed
    wanted: float
    leaks: list[Step] = field(default_factory=list)  # steps that have to be exact for a good result
    repaired: float = 0.0  # digits of the result when only those steps are exact
    advice: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.digits is not None and self.digits >= self.wanted

    def __str__(self) -> str:
        if self.digits is None:
            lines = [f"{self.name}: the result could not be followed, so nothing can be said about it."]
            if not self.notes:
                lines.append("    Only floats are followed. If the inputs are integers, pass 5.0 in place of 5.")
        else:
            lines = [f"{self.name}: {self.digits:.1f} correct digits, {self.wanted:.0f} wanted"]
            if not self.ok:
                lines += [f"    got    {_short(self.result)}", f"    exact  {_short(self.exact)}"]
        for step, text in zip(self.leaks, self.advice, strict=True):
            lines += ["", *_shown(step)]
            lines += [f"    {text}"] if text else []
        if self.leaks:
            which = "this step" if len(self.leaks) == 1 else f"these {len(self.leaks)} steps"
            lines += ["", f"With only {which} done exactly, the result has {self.repaired:.1f} correct digits."]
        elif self.digits is not None and not self.ok:
            lines += ["", "No single step stands out: the loss is spread over the calculation."]
        lines += ["", *(f"note: {note}" for note in self.notes)] if self.notes else []
        return "\n".join(lines)


def _short(value) -> str:
    text = " ".join(repr(value).split())
    return text if len(text) <= 100 else text[:97] + "..."


def _near(file: str) -> str:
    """The path as the user would type it."""
    try:
        return str(Path(file).relative_to(Path.cwd()))
    except ValueError:
        return file


def _shown(step: Step) -> list[str]:
    place = step.place
    lines = [
        f"{_near(place.file)}:{place.line}: {step.digits_in:.1f} correct digits go in, {step.digits_out:.1f} come out"
    ]
    source = place.source()
    if source:
        # Columns count bytes, and they end on another line when the expression does.
        start = len(source.encode()[: place.column].decode(errors="ignore"))
        end = len(source.encode()[: place.end_column].decode(errors="ignore"))
        width = (end if place.end_line == place.line else len(source)) - start
        indent = len(source) - len(source.lstrip())
        lines += [f"    {source.strip()}", "    " + " " * (start - indent) + "^" * max(1, width)]
    signs = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "power": "**"}
    numbers = ["?" if v is None else repr(v) for v in step.example]
    if len(numbers) == 2 and place.operation in signs:
        lines.append(f"    {numbers[0]} {signs[place.operation]} {numbers[1]}")
    elif numbers:
        lines.append(f"    {place.operation}({', '.join(numbers)})")
    return lines


def _run(function: Callable, args: tuple, options: dict, digits: int, repairs=frozenset()) -> tuple[Trace, object]:
    if state.trace is not None:
        raise RuntimeError("digitleak.check cannot run inside another check")
    trace = state.trace = Trace(Exact(digits), repairs)
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"), patched(function):
            warnings.simplefilter("ignore", RuntimeWarning)
            args, options = trace_value(deepcopy(args)), trace_value(deepcopy(options))
            result = _settle(function(*args, **options))
            trace.lost_floats()
            return trace, result
    finally:
        state.trace = None


def _settle(value):
    """Swap traced values for their operands, so that the result can be read after the run."""
    if is_traced(value):
        return item_of(value)
    if type(value) in (list, tuple):
        return type(value)(_settle(v) for v in value)
    if type(value) is dict:
        return {k: _settle(v) for k, v in value.items()}
    return value


def _items(value) -> list:
    if isinstance(value, Item):
        return [value]
    children = value.values() if type(value) is dict else value if type(value) in (list, tuple) else ()
    return [item for child in children for item in _items(child)]


def _has_floats(value) -> bool:
    if type(value) in (list, tuple):
        return any(map(_has_floats, value))
    if type(value) is dict:
        return any(map(_has_floats, value.values()))
    return isinstance(value, float) or (isinstance(value, np.ndarray | np.generic) and value.dtype.kind in "fc")


def _digits(result, near_zero: float) -> float | None:
    items = _items(result)
    if not items or _has_floats(result):  # nothing, or not all, of the result was followed
        return None
    found = math.inf
    for item in items:
        digits = np.atleast_1d(item.digits)
        if near_zero:
            errors = np.atleast_1d(np.asarray(item.plain) - np.asarray(item.exact, dtype=object))
            digits = digits[~np.array([abs(e) <= near_zero for e in errors.flat], dtype=bool).reshape(digits.shape)]
        found = min(found, digits.min(initial=FULL[np.float64]))
    return float(found)


def _same(a, b, exact: Exact) -> bool:
    """Do two precisions give the same exact result, as far as a float can tell?"""
    mp = exact.mp
    for one, other in zip(_items(a), _items(b), strict=True):
        for x, y in zip(np.ravel(one.exact), np.ravel(other.exact), strict=True):
            x = mp.mpf(x)
            if not mp.isfinite(x) or not mp.isfinite(y):
                if x != y and not (mp.isnan(x) and mp.isnan(y)):
                    return False
            elif abs(x - y) > max(abs(y) * mp.mpf(10) ** -20, mp.mpf(10) ** -340):
                return False
    return True


def _rebuilt(value, exact: Exact | None):
    """The result as the caller knows it: the floats, or the exact numbers rounded once."""
    if isinstance(value, Item):
        if exact is None:
            return value.plain
        kind = np.asarray(value.plain).dtype
        found = exact.rounded(value.exact, kind)
        return float(found) if type(value.plain) is float else found
    if type(value) in (list, tuple):
        return type(value)(_rebuilt(v, exact) for v in value)
    if type(value) is dict:
        return {k: _rebuilt(v, exact) for k, v in value.items()}
    return value


def _equal(a, b) -> bool:
    if type(a) in (list, tuple) and type(a) is type(b):
        return len(a) == len(b) and all(map(_equal, a, b))
    if type(a) is dict and type(b) is dict:
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:
        return bool(np.all(a == b))


def check(function: Callable, *args, digits: float | None = None, near_zero: float = 0.0, **options) -> Report:
    """Call `function` and count the correct digits of its result.

    The arguments count as exact. `digits` is how many the result should have: 10 by default, or 4 for float32.
    Numbers that are off by at most `near_zero` count as right, for results that should be zero.
    When the result has fewer digits, the function runs again with some steps done exactly, until only the steps that
    matter are left.
    """
    name = getattr(function, "__name__", "function")
    ordinary = function(*deepcopy(args), **deepcopy(options))
    precision = START
    trace, result = _run(function, args, options, precision)
    settled = False
    while not settled and 2 * precision <= MOST:
        precision *= 2
        finer, again = _run(function, args, options, precision)
        same_shape = len(_items(result)) == len(_items(again))
        settled = same_shape and same_path(trace, finer) and _same(result, again, finer.exact)
        trace, result = finer, again
    notes = [f"{_near(file)}:{line}: {text}" for file, line, text in trace.notes]
    if not _equal(ordinary, _rebuilt(result, None)):
        notes.append("two runs of the function gave different results; is it random, or does it keep state?")
    found = _digits(result, near_zero) if settled else None
    if not settled:
        notes.append(f"the exact result still changes at {precision} digits")
    wanted = _wanted(result) if digits is None else digits
    exact = _rebuilt(result, trace.exact)
    report = Report(name, ordinary, exact, found, wanted, notes=notes)
    if found is not None and found < wanted:
        report.leaks, report.repaired = _culprits(function, args, options, precision, trace, found, wanted, near_zero)
        report.advice = [advice(step, trace) for step in report.leaks]
    return report


def _wanted(result) -> float:
    types = {np.asarray(item.plain).dtype.type for item in _items(result)}
    return 10 if types <= {np.float64} else 4 if types <= {np.float64, np.float32} else 2


def _culprits(function, args, options, precision, trace, found, wanted, near_zero) -> tuple[list[Step], float]:
    """The smallest set of steps, taken as early as possible, that makes the result good when done exactly."""
    lossy = sorted((s for s in trace.steps.values() if s.loss > 0.5), key=lambda s: -s.loss)[:CANDIDATES]
    kept = {s.place: s for s in sorted(lossy, key=lambda s: s.order)}

    def with_repairs(places) -> float:
        try:
            return _digits(_run(function, args, options, precision, frozenset(places))[1], near_zero) or 0.0
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            return 0.0

    best = with_repairs(kept) if kept else found
    if best < min(wanted, found + 2):
        return [], found
    goal = max(min(best - 1, wanted + 2), found + 1)
    for place in list(reversed(kept)):
        others = [p for p in kept if p != place]
        if others and with_repairs(others) >= goal:
            del kept[place]
    return list(kept.values()), with_repairs(kept)


def assert_accurate(function: Callable, *args, digits: float | None = None, near_zero: float = 0.0, **options):
    """For tests: return the result of the function, or raise AccuracyError with the report."""
    report = check(function, *args, digits=digits, near_zero=near_zero, **options)
    if not report.ok:
        raise AccuracyError(str(report))
    return report.result
