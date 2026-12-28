"""While a function is traced, NumPy's constructors and the math module return traced values."""

import math
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from types import CodeType, FunctionType

import numpy as np

from digitleak.traced import (
    SHAPE,
    SPECIAL,
    SUMS,
    Traced,
    _gather,
    _holds_scalar,
    apply,
    array_function,
    finish,
    is_traced,
    item_of,
    plain,
    restart,
    state,
    trace_value,
)  # fmt: skip

CREATE = {
    "arange", "empty", "empty_like", "eye", "frombuffer", "fromfunction", "fromiter", "full", "full_like", "genfromtxt",
    "geomspace", "identity", "linspace", "load", "loadtxt", "logspace", "meshgrid", "ones", "ones_like", "tri", "zeros",
    "zeros_like",
}  # fmt: skip
CONVERT = ("array", "asarray", "asanyarray", "ascontiguousarray", "asarray_chkfinite")
MATH = {
    "sqrt": "sqrt", "cbrt": "cbrt", "exp": "exp", "exp2": "exp2", "expm1": "expm1", "log2": "log2", "log10": "log10",
    "log1p": "log1p", "sin": "sin", "cos": "cos", "tan": "tan", "asin": "arcsin", "acos": "arccos", "atan": "arctan",
    "atan2": "arctan2", "sinh": "sinh", "cosh": "cosh", "tanh": "tanh", "asinh": "arcsinh", "acosh": "arccosh",
    "atanh": "arctanh", "fabs": "fabs", "pow": "power", "fmod": "fmod", "copysign": "copysign", "radians": "radians",
    "degrees": "degrees", "gamma": "gamma", "lgamma": "lgamma", "erf": "erf", "erfc": "erfc",
}  # fmt: skip
WHOLE = {"floor", "ceil", "trunc", "isnan", "isinf", "isfinite", "isclose"}  # their results are not floats


INSIDE = {"digitleak", "mpmath", "numpy"}  # these go on with the original functions


@cache
def _inside(module: str) -> bool:
    return module.partition(".")[0] in INSIDE


def _outside(old, new):
    def choose(*args, **options):
        module = sys._getframe(1).f_globals.get("__name__", "")
        return (old if _inside(module) else new)(*args, **options)

    return choose


def _create(function):
    def create(*args, **options):
        return trace_value(function(*(plain(a) for a in args), **{k: plain(v) for k, v in options.items()}))

    return create


def _convert(function):
    def convert(value, dtype=None, *args, **options):
        value = _gather(value)
        if not isinstance(value, Traced):
            return trace_value(function(plain(value), dtype, *args, **options))
        same = dtype is None or np.dtype(dtype) == value.dtype
        if function is np.array and options.get("copy", True):
            return value.copy() if same else value.astype(dtype)
        return value if same else value.astype(dtype)

    return convert


def _with_lists(function):
    """NumPy only hands a call over when an array is involved, not for a list of traced numbers."""

    def call(*args, **options):
        if any(type(a) in (list, tuple) and _holds_scalar(a) for a in args):
            return array_function(function, tuple(_gather(a) for a in args), options)
        return function(*args, **options)

    return call


def _math(function, name: str):
    def call(*values):
        if not any(is_traced(v) for v in values):
            return function(*values)
        return apply(name, values, function)

    return call


def _log(value, *base):
    if not any(is_traced(v) for v in (value, *base)):
        return ORIGINAL_LOG(value, *base)
    result = apply("log", (value,), ORIGINAL_LOG)
    return result / apply("log", (base[0],), ORIGINAL_LOG) if base else result


def _hypot(*values):
    if not any(is_traced(v) for v in values):
        return ORIGINAL_HYPOT(*values)
    exact = state.trace.exact
    items = [item_of(v) for v in values]
    total = sum((i.exact * i.exact for i in items), exact.zero)
    return finish("hypot", items, ORIGINAL_HYPOT(*map(plain, values)), exact.mp.sqrt(total), elementwise=False)


def _fold(function, start: int):
    def call(values, **options):
        values = list(values)
        if options or not any(is_traced(v) for v in values):
            return function(values, **options)
        items = [item_of(v) for v in values]
        total = state.trace.exact.mp.mpf(start)
        for item in items:
            total = total * item.exact if start else total + item.exact
        value = function([i.plain for i in items])
        return finish(function.__name__, items, float(value), total, elementwise=False)

    return call


def _sum(values, /, start=0):
    """Python 3.12 and later add plain floats more carefully than `+` does."""
    values = list(values)
    if not any(is_traced(v) and np.ndim(v) == 0 for v in values) or any(np.ndim(v) for v in values):
        return sum(values, start)
    items = [item_of(v) for v in (start, *values)]
    value = sum((i.plain for i in items[1:]), items[0].plain)
    return finish("sum", items, value, sum((i.exact for i in items), state.trace.exact.zero), elementwise=False)


def _unknown(function):
    def call(*args, **options):
        result = function(*(plain(a) for a in args), **{k: plain(v) for k, v in options.items()})
        followed = any(is_traced(a) for a in args) and function.__name__ not in WHOLE
        return restart(result, f"math.{function.__name__}") if followed else result

    return call


ORIGINAL_LOG, ORIGINAL_HYPOT = math.log, math.hypot


def _replacements() -> list[tuple]:
    changes = [(np, name, _create(getattr(np, name))) for name in CREATE]
    changes += [(np, name, _convert(getattr(np, name))) for name in CONVERT]
    lists = [n for n in (*SHAPE, *SUMS, *SPECIAL) if callable(getattr(np, n, None))]
    changes += [(np, name, _with_lists(getattr(np, name))) for name in lists]
    for name, function in vars(math).items():
        if not callable(function) or name.startswith("_"):
            continue
        if name in MATH:
            change = _math(function, MATH[name])
        else:
            change = {"log": _log, "hypot": _hypot, "fsum": _fold(math.fsum, 0), "prod": _fold(math.prod, 1)}.get(name)
        changes.append((math, name, change or _unknown(function)))
    return changes


def _constant(value):
    """Floats written in the code are followed too."""
    if type(value) is float:
        return trace_value(value)
    if type(value) is tuple:
        return tuple(_constant(v) for v in value)
    return _with_constants(value) if isinstance(value, CodeType) else value


def _with_constants(code: CodeType) -> CodeType:
    return code.replace(co_consts=tuple(_constant(v) for v in code.co_consts))


def _global(value):
    """Floats, float arrays and plain collections of floats at the top of a module."""
    if type(value) in (list, tuple):
        return trace_value(value) if value and all(type(v) is float for v in value) else value
    if type(value) is dict:
        return {k: trace_value(v) if type(v) is float else v for k, v in value.items()}
    return trace_value(value) if type(value) is float or isinstance(value, np.ndarray) else value


def _functions(function) -> list[FunctionType]:
    """The function and everything else that its module defines."""
    function = getattr(function, "__func__", function)
    if not isinstance(function, FunctionType):
        return []
    found = {id(function): function}
    values = [v for v in function.__globals__.values() if getattr(v, "__module__", None) == function.__module__]
    for value in values:
        for member in vars(value).values() if isinstance(value, type) else (value,):
            member = getattr(member, "__func__", member)
            if isinstance(member, FunctionType) and member.__module__ == function.__module__:
                found[id(member)] = member
    return list(found.values())


@contextmanager
def patched(function) -> Iterator[None]:
    """Replace the functions in both modules, and where the user's module imported them by name."""
    functions = [(f, f.__code__) for f in _functions(function)]
    names = getattr(getattr(function, "__func__", function), "__globals__", {})
    numbers = {k: v for k, v in names.items() if isinstance(v, float | list | tuple | dict | np.ndarray)}
    numbers = {k: v for k, v in numbers.items() if not k.startswith("__")}
    own_sum = "sum" in names
    changes = []
    for module, name, new in _replacements():
        old = getattr(module, name)
        changes.append((module, name, old, _outside(old, new)))
    by_id = {id(old): new for _, _, old, new in changes}
    imported = {name: value for name, value in names.items() if id(value) in by_id}
    try:
        for module, name, _, new in changes:
            setattr(module, name, new)
        names.update({name: by_id[id(value)] for name, value in imported.items()})
        names.update({name: _global(value) for name, value in numbers.items()})
        if not own_sum:
            names["sum"] = _sum
        for changed, code in functions:
            changed.__code__ = _with_constants(code)
        yield
    finally:
        for module, name, old, _ in changes:
            setattr(module, name, old)
        names.update(imported | numbers)
        if not own_sum:
            names.pop("sum", None)
        for changed, code in functions:
            changed.__code__ = code
