"""Arithmetic with many digits, on single numbers and on NumPy arrays of them."""

import math
from collections.abc import Callable

import mpmath
import numpy as np

HUGE = 1e7  # exp(HUGE) is far outside every float type
FULL = {np.float64: -math.log10(2**-53), np.float32: -math.log10(2**-24), np.float16: -math.log10(2**-11)}


class Exact:
    """One precision: number types, functions and the comparison with ordinary floats."""

    def __init__(self, digits: int):
        self.mp = mp = mpmath.mp.clone()
        mp.dps = digits
        self.zero, self.inf, self.nan = mp.mpf(0), mp.inf, mp.nan
        self.lift = np.frompyfunc(self.number, 1, 1)
        one = {
            "negative": lambda a: -a,
            "positive": lambda a: a,
            "absolute": abs,
            "fabs": abs,
            "square": lambda a: a * a,
            "reciprocal": lambda a: self._divide(mp.mpf(1), a),
            "sqrt": mp.sqrt,
            "cbrt": lambda a: mp.sign(a) * mp.cbrt(abs(a)),
            "exp": self._exp,
            "exp2": lambda a: self._exp(a * mp.ln2),
            "expm1": lambda a: mp.expm1(a) if abs(a) < 1 else self._exp(a) - 1,
            "log": mp.log,
            "log2": lambda a: mp.log(a) / mp.ln2,
            "log10": lambda a: mp.log(a) / mp.ln10,
            "log1p": lambda a: mp.log1p(a) if abs(a) < 0.5 else mp.log(1 + a),
            "sin": mp.sin,
            "cos": mp.cos,
            "tan": mp.tan,
            "arcsin": mp.asin,
            "arccos": mp.acos,
            "arctan": mp.atan,
            "sinh": lambda a: mp.sinh(a) if abs(a) < HUGE else a * self.inf,
            "cosh": lambda a: mp.cosh(a) if abs(a) < HUGE else self.inf,
            "tanh": lambda a: mp.tanh(a) if abs(a) < HUGE else mp.sign(a),
            "arcsinh": mp.asinh,
            "arccosh": mp.acosh,
            "arctanh": mp.atanh,
            "sign": mp.sign,
            "floor": mp.floor,
            "ceil": mp.ceil,
            "trunc": lambda a: mp.sign(a) * mp.floor(abs(a)),
            "rint": mp.nint,
            "deg2rad": lambda a: a * mp.pi / 180,
            "radians": lambda a: a * mp.pi / 180,
            "rad2deg": lambda a: a * 180 / mp.pi,
            "degrees": lambda a: a * 180 / mp.pi,
            "gamma": mp.gamma,
            "lgamma": lambda a: mp.log(abs(mp.gamma(a))) if a < 0 else mp.loggamma(a),
            "erf": mp.erf,
            "erfc": mp.erfc,
        }
        two = {
            "add": lambda a, b: a + b,
            "subtract": lambda a, b: a - b,
            "multiply": lambda a, b: a * b,
            "divide": self._divide,
            "power": self._power,
            "float_power": self._power,
            "arctan2": mp.atan2,
            "hypot": lambda a, b: mp.sqrt(a * a + b * b),
            "logaddexp": lambda a, b: max(a, b) + (mp.log1p(self._exp(-abs(a - b))) if a != b else mp.ln2),
            "maximum": max,
            "minimum": min,
            "fmax": max,
            "fmin": min,
            "copysign": lambda a, b: abs(a) if b >= 0 else -abs(a),
            "floor_divide": lambda a, b: mp.floor(self._divide(a, b)),
            "remainder": lambda a, b: a - b * mp.floor(self._divide(a, b)),
            "fmod": lambda a, b: mp.sign(a) * (abs(a) - abs(b) * mp.floor(self._divide(abs(a), abs(b)))),
        }
        self.scalar = {name: self._real(name, function) for name, function in (one | two).items()}
        self.array = {name: np.frompyfunc(f, 1 if name in one else 2, 1) for name, f in self.scalar.items()}

    def number(self, value):
        return value if isinstance(value, self.mp.mpf) else self.mp.mpf(_simple(value))

    def _real(self, name: str, function: Callable) -> Callable:
        """Undefined results become nan, and infinity and nan follow NumPy's rules."""
        mp = self.mp
        ordinary = getattr(np, name, None) or getattr(math, name)

        def safe(*values):
            if not all(map(mp.isfinite, values)):
                with np.errstate(all="ignore"):
                    return mp.mpf(float(ordinary(*map(float, values))))
            try:
                result = function(*values)
            except (ValueError, ZeroDivisionError, OverflowError):
                return self.nan
            return self.nan if isinstance(result, mp.mpc) else result

        return safe

    def _divide(self, a, b):
        if b == 0:
            return self.nan if a == 0 else self.inf * self.mp.sign(a)
        return a / b

    def _exp(self, a):
        if abs(a) > HUGE:
            return self.zero if a < 0 else self.inf
        return self.mp.exp(a)

    def _power(self, a, b):
        if b == int(b) and abs(b) <= 1024:
            return a ** int(b) if a != 0 or b >= 0 else self.inf
        if a == 0:
            return self.zero if b > 0 else self.inf
        if a < 0 and b != int(b):
            return self.nan
        size = self._exp(b * self.mp.log(abs(a)))
        return -size if a < 0 and int(b) % 2 else size

    @staticmethod
    def full(dtype) -> float:
        """The digits that a float type can hold."""
        return FULL.get(np.dtype(dtype).type, FULL[np.float64])

    def rounded(self, exact, dtype):
        """The float nearest to each exact number."""
        if isinstance(exact, np.ndarray):
            with np.errstate(over="ignore"):
                return exact.astype(np.float64).astype(dtype)
        with np.errstate(over="ignore"):
            return np.dtype(dtype).type(float(exact))

    def digits(self, value, exact) -> np.ndarray:
        """How many leading digits of each float are right, at most what its type can hold."""
        full = self.full(value.dtype)
        if not isinstance(value, np.ndarray):
            near, number = self.rounded(exact, value.dtype), float(value)
            same = near == number or (near != near and number != number)
            return np.array(full if same else min(full, self._digits(number, exact, value.dtype)))
        found = np.full(value.shape, full)
        near = np.asarray(self.rounded(exact, value.dtype))
        wrong = ~((near == value) | (np.isnan(near) & np.isnan(value)))
        exact = np.asarray(exact, dtype=object)
        for index in zip(*np.nonzero(np.atleast_1d(wrong)), strict=True):
            place = index if value.ndim else ()
            found[place] = min(full, self._digits(float(value[place]), exact[place], value.dtype))
        return found

    def _digits(self, value: float, exact, dtype) -> float:
        if not math.isfinite(value) or not self.mp.isfinite(exact):
            return 0.0
        size = max(abs(exact), self.mp.mpf(float(np.finfo(dtype).tiny)))
        error = abs(self.mp.mpf(value) - exact)
        return 0.0 if error >= size else -math.log10(float(error / size)) if error else math.inf

    def solve(self, matrix: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, object]:
        """Gaussian elimination with row swaps: the solution and the determinant."""
        a, b, sign = matrix.copy(), right.copy(), 1
        size = len(a)
        for column in range(size):
            pivot = max(range(column, size), key=lambda row: abs(a[row, column]))
            if a[pivot, column] == 0:
                return np.full_like(b, self.nan), self.zero
            if pivot != column:
                a[[column, pivot]], b[[column, pivot]], sign = a[[pivot, column]], b[[pivot, column]], -sign
            for row in range(column + 1, size):
                factor = a[row, column] / a[column, column]
                a[row, column:] = a[row, column:] - factor * a[column, column:]
                b[row] = b[row] - factor * b[column]
        determinant = self.mp.mpf(sign)
        for row in reversed(range(size)):
            b[row] = (b[row] - a[row, row + 1 :] @ b[row + 1 :] if row + 1 < size else b[row]) / a[row, row]
            determinant *= a[row, row]
        return b, determinant


def _simple(value):
    if isinstance(value, np.integer | np.bool_ | bool):
        return int(value)
    return float(value) if isinstance(value, float | np.floating) else value
