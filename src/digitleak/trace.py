"""What happened during one run: which step of the user's code lost how many digits."""

import linecache
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from digitleak.exact import Exact

INSIDE = (str(Path(__file__).parent), str(Path(np.__file__).parent))


class Place(NamedTuple):
    """One operation in the source: what the interpreter was running, down to the column."""

    file: str
    line: int
    column: int
    end_line: int
    end_column: int
    operation: str

    def source(self) -> str:
        return linecache.getline(self.file, self.line).rstrip()


@dataclass
class Step:
    """All runs of the operation in one place."""

    place: Place
    order: int
    runs: int = 0
    loss: float = 0.0  # digits lost at worst, in one run and element
    digits_in: float = 0.0  # at that moment
    digits_out: float = 0.0
    example: tuple = ()  # the numbers at that moment
    history: tuple = ()  # how each was made: the operation, its inputs, its exact inputs
    target: object = None  # the exact result at that moment
    overflow: bool = False
    feeds_itself: bool = False


@dataclass
class Trace:
    exact: Exact
    repairs: frozenset[Place] = frozenset()  # steps whose result is replaced by the right one
    steps: dict[Place, Step] = field(default_factory=dict)
    notes: Counter = field(default_factory=Counter)  # (file, line, text)
    floats: dict[int, list] = field(default_factory=dict)  # results of float(x): value, operand, used again?, place
    path: list[tuple[float, float]] = field(default_factory=list)  # exact result and scale of every step
    _positions: dict = field(default_factory=dict)

    def place(self, operation: str) -> Place:
        frame = sys._getframe(1)
        while frame.f_back and frame.f_code.co_filename.startswith(INSIDE):
            frame = frame.f_back
        key = (frame.f_code, frame.f_lasti)
        if key not in self._positions:
            line, end_line, column, end_column = list(frame.f_code.co_positions())[frame.f_lasti // 2]
            line = line or frame.f_lineno
            self._positions[key] = (
                frame.f_code.co_filename, line, column or 0, end_line or line, end_column or 0,
            )  # fmt: skip
        return Place(*self._positions[key], operation)

    def note(self, text: str) -> None:
        place = self.place(text)
        self.notes[place.file, place.line, text] += 1

    def lost_floats(self) -> None:
        for _, item, used, place in self.floats.values():
            if not used and item.place:
                self.notes[place.file, place.line, "after float() the value is not followed"] += 1

    def step(self, operation: str, inputs: list, value, exact, elementwise: bool):
        """Record one run of an operation. Returns the value to go on with, its digits and its place."""
        place = self.place(operation)
        if place in self.repairs:
            value = self.exact.rounded(exact, value.dtype)
        digits = self.exact.digits(value, exact)
        sizes = [_size(item.exact) for item in inputs]
        self.path.append((_size(exact), max(sizes, default=0.0)))
        step = self.steps.setdefault(place, Step(place, len(self.steps)))
        step.runs += 1
        full = self.exact.full(value.dtype)
        known = []
        for item in inputs:
            if item.place == place:
                step.feeds_itself = True
            else:
                known.append(np.minimum(item.digits, full))
        before = np.float64(full)
        for item in known:
            before = np.minimum(before, item if elementwise else item.min(initial=full))
        lost = np.broadcast_to(before, digits.shape) - digits if digits.ndim else before - digits
        if lost.size and lost.max() > step.loss:
            index = np.unravel_index(int(lost.argmax()), lost.shape)
            step.loss = float(lost[index])
            step.digits_out = float(digits[index])
            step.digits_in = step.digits_out + step.loss
            step.target = exact[index] if index else exact
            step.overflow = bool(np.isinf(np.asarray(value)[index])) and self.exact.mp.isfinite(step.target)
            step.example = tuple(_pick(item.plain, index, digits.shape) for item in inputs) if elementwise else ()
            step.history = tuple(
                (how[0], *(tuple(_pick(v, index, digits.shape) for v in values) for values in how[1:]))
                for how in ((item.made_by or ("", (), ())) for item in inputs)
            )
        return value, digits, place


def _size(exact) -> float:
    """One float that stands for a whole result."""
    if isinstance(exact, np.ndarray):
        exact = sum(abs(e) for e in exact.flat[:: max(1, exact.size // 4)])
    return float(exact)


def same_path(first: Trace, second: Trace) -> bool:
    """Did two precisions agree all the way? A wrong answer can be stable, but not the way to it."""
    if len(first.path) != len(second.path):
        return False
    pairs = zip(first.path, second.path, strict=True)
    return all(a == b or (a != a and b != b) or abs(a - b) <= 1e-9 * max(abs(b), scale) for (a, _), (b, scale) in pairs)


def _pick(values, index: tuple, shape: tuple):
    """The element of a broadcast input that belongs to one element of the output."""
    values = np.asarray(values)
    if values.ndim > len(shape):
        return None
    try:
        found = np.broadcast_to(values, shape)[index]
        return found.item() if isinstance(found, np.ndarray | np.generic) else found
    except ValueError:
        return None
