"""Floats and arrays that carry the exact value along with the ordinary one."""

import operator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from digitleak.trace import Place, Trace

FLOATS = (np.float64, np.float32, np.float16)
COMPARE = {"less": operator.lt, "less_equal": operator.le, "greater": operator.gt, "greater_equal": operator.ge}
NO_NUMBER = {"equal", "not_equal", "isfinite", "isinf", "isnan", "signbit", "logical_and", "logical_or",
             "logical_not", "logical_xor"}  # fmt: skip
NO_ERROR = {"positive", "negative", "absolute", "fabs", "maximum", "minimum", "fmax", "fmin", "copysign"}
SHAPE = {
    "append", "array_split", "atleast_1d", "atleast_2d", "atleast_3d", "broadcast_arrays", "broadcast_to", "choose",
    "clip", "column_stack", "compress", "concatenate", "copy", "delete", "diag", "diagflat", "diagonal", "dsplit",
    "dstack", "expand_dims", "extract", "flip", "fliplr", "flipud", "hsplit", "hstack", "insert", "moveaxis", "pad",
    "ravel", "real", "repeat", "reshape", "resize", "roll", "rollaxis", "rot90", "select", "split", "squeeze", "stack",
    "swapaxes", "take", "take_along_axis", "tile", "transpose", "tril", "triu", "unstack", "vsplit", "vstack", "where",
}  # fmt: skip
SUMS = {
    "average", "convolve", "correlate", "cross", "cumprod", "cumsum", "diff", "dot", "ediff1d", "einsum", "inner",
    "kron", "matvec", "mean", "outer", "polyval", "prod", "sum", "tensordot", "trace", "trapezoid", "vander", "vdot",
    "vecdot", "vecmat",
}  # fmt: skip


class _State:
    trace: Trace | None = None


state = _State()


@dataclass
class Item:
    """One operand: the float, the exact number, and where it came from. Arrays share memory with their views."""

    plain: Any
    exact: Any
    digits: np.ndarray
    place: Place | None = None
    made_by: tuple | None = None  # (operation, inputs, exact inputs)


def item_of(value) -> Item:
    trace = state.trace
    found = getattr(value, "_item", None)
    if found is not None:
        return found
    if isinstance(value, Traced):
        trace.note("a NumPy method that is not followed")
        value = value.view(np.ndarray)
    if type(value) is float and id(value) in trace.floats:
        trace.floats[id(value)][2] = True
        return trace.floats[id(value)][1]
    exact = trace.exact.lift(value)
    shape = value.shape if isinstance(value, np.ndarray) else ()
    kind = value.dtype if isinstance(value, np.ndarray | np.generic) else np.float64
    if shape and not isinstance(exact, np.ndarray):
        exact = np.full(shape, exact, dtype=object)
    return Item(value, exact, np.full(shape, trace.exact.full(kind)))


def is_traced(value) -> bool:
    return isinstance(value, (Traced, *TracedScalar)) or (type(value) is float and id(value) in state.trace.floats)


def plain(value):
    if isinstance(value, Traced):
        return value.view(np.ndarray)
    if isinstance(value, TracedScalar):
        return value._item.plain
    if isinstance(value, list | tuple) and type(value) in (list, tuple):
        return type(value)(plain(v) for v in value)
    return value


def _exact(value):
    """The exact twin of an argument. Integers, axes and options stay as they are."""
    if is_traced(value) or (isinstance(value, np.ndarray) and value.dtype.kind == "f"):
        return item_of(value).exact
    if isinstance(value, list | tuple) and type(value) in (list, tuple):
        return type(value)(_exact(v) for v in value)
    return value


def trace_value(value):
    """An input of the user's function: floats and float arrays start to be followed, taken as exact."""
    if isinstance(value, np.ndarray) and value.dtype.type in FLOATS:
        return wrap(item_of(value))
    if type(value) in (float, *FLOATS):
        return wrap(item_of(value))
    if type(value) in (list, tuple, set):
        return type(value)(trace_value(v) for v in value)
    if type(value) is dict:
        return {k: trace_value(v) for k, v in value.items()}
    return value


def wrap(item: Item):
    if isinstance(item.plain, np.ndarray):
        if item.plain.ndim == 0:
            return wrap(replace(item, plain=item.plain[()], exact=_single(item.exact)))
        result = item.plain.view(Traced)
        result._item = item
        return result
    return SCALARS[type(item.plain)](item)


def _single(exact):
    return exact[()] if isinstance(exact, np.ndarray) else exact


def restart(value, what: str):
    """A result that could not be followed counts as exact from here on, and the report says so."""
    if isinstance(value, tuple | list):
        return type(value)(restart(v, what) for v in value) if type(value) in (tuple, list) else value
    if isinstance(value, np.ndarray | np.generic | float) and np.asarray(value).dtype.kind in "fc":
        state.trace.note(f"{what} is not followed")
    return trace_value(value)


def finish(operation: str, items: list[Item], value, exact, elementwise: bool = True):
    """Compare a result with its exact twin and wrap it."""
    trace, was_float = state.trace, type(value) is float
    value = np.float64(value) if was_float else value
    if value.dtype.type not in FLOATS:
        return restart(value, operation)
    if isinstance(value, np.ndarray) and not isinstance(exact, np.ndarray):
        exact = np.full(value.shape, exact, dtype=object)
    if isinstance(value, np.ndarray) and exact.dtype != object:
        exact = trace.exact.lift(exact)
    value, digits, place = trace.step(operation, items, value, exact, elementwise)
    inputs = items if elementwise else ()
    made_by = (operation, tuple(item.plain for item in inputs), tuple(item.exact for item in inputs))
    return wrap(Item(float(value) if was_float else value, exact, digits, place, made_by))


def apply(name: str, values: tuple, compute):
    """An elementwise function: `compute` works on ordinary floats, the exact twin is looked up by name."""
    items = [item_of(v) for v in values]
    value = compute(*(item.plain for item in items))
    functions = state.trace.exact
    if np.ndim(value):
        exact = functions.array[name](*(item.exact for item in items))
    else:
        exact = functions.scalar[name](*(_single(item.exact) for item in items))
    return finish(name, items, value, exact)


def compare(name: str, values: tuple, compute):
    items = [item_of(v) for v in values]
    result = compute(*(item.plain for item in items))
    if name in COMPARE and np.any(np.asarray(COMPARE[name](*(item.exact for item in items)), dtype=bool) != result):
        state.trace.note("this comparison goes the other way with exact numbers")
    return result


def _store(target, result) -> Any:
    """Write a result into `out`, and its exact twin next to it."""
    item = item_of(result)
    if not isinstance(target, Traced) or target._item is None:
        state.trace.note("a result stored in an array that is not followed")
        np.copyto(target, item.plain, casting="same_kind")
        return target
    _write(target, ..., item)
    return target


def _write(target: "Traced", index, item: Item) -> None:
    own = target._item
    own.plain[index] = item.plain
    own.exact[index] = item.exact
    digits = np.minimum(item.digits, state.trace.exact.full(own.plain.dtype))
    if np.asarray(item.plain).dtype != own.plain.dtype:  # stored in a smaller type
        digits = state.trace.exact.digits(own.plain[index], own.exact[index])
    own.digits[index] = digits
    own.place, own.made_by = item.place, item.made_by


def ufunc_call(ufunc, method: str, inputs: tuple, options: dict):
    name, out = ufunc.__name__, options.pop("out", None)
    result = _ufunc_result(ufunc, method, name, inputs, options)
    if out is None or result is NotImplemented:
        return result
    targets = out if isinstance(out, tuple) else (out,)
    results = result if isinstance(result, tuple) else (result,)
    stored = tuple(r if t is None else _store(t, r) for t, r in zip(targets, results, strict=True))
    return stored if isinstance(result, tuple) else stored[0]


def _ufunc_result(ufunc, method, name, inputs, options):
    functions = state.trace.exact.array
    options = {k: v for k, v in options.items() if not (k == "where" and v is True)}
    if method == "__call__":
        if name in COMPARE or name in NO_NUMBER:
            return compare(name, inputs, lambda *v: ufunc(*v, **options))
        if name in functions and "where" not in options:
            return apply(name, inputs, lambda *v: ufunc(*v, **options))
        if ufunc is np.matmul:
            return array_function(np.matmul, inputs, options)
    elif method in ("reduce", "accumulate", "outer", "reduceat") and name in functions and "where" not in options:
        if name in ("add", "multiply", "maximum", "minimum", "subtract"):
            value = getattr(ufunc, method)(*map(plain, inputs), **options)
            options.pop("dtype", None)
            exact = getattr(ufunc, method)(*(_exact(v) for v in inputs), **options)
            items = [item_of(v) for v in inputs if is_traced(v)]
            return finish(f"{name}.{method}", items, value, exact, elementwise=False)
    elif method == "at" and name in ("add", "subtract", "multiply") and isinstance(inputs[0], Traced):
        target, index, *rest = inputs
        own, items = target._item, [item_of(v) for v in (target, *rest)]
        value, exact = own.plain.copy(), own.exact.copy()
        ufunc.at(value, plain(index), *(i.plain for i in items[1:]))
        ufunc.at(exact, plain(index), *(i.exact for i in items[1:]))
        _write(target, ..., item_of(finish(f"{name}.at", items, value, exact, elementwise=False)))
        return None
    return restart(getattr(ufunc, method)(*map(plain, inputs), **options), f"np.{name}")


def array_function(function, args: tuple, options: dict):
    name = function.__name__
    if name in SPECIAL:
        done = SPECIAL[name](*args, **options)
        if done is not NotImplemented:
            return done
    options = {k: v for k, v in options.items() if v is not np._NoValue}
    out = options.pop("out", None)
    value = function(*map(plain, args), **{k: plain(v) for k, v in options.items()})
    if name in SHAPE or name in SUMS or name == "matmul":
        options.pop("dtype", None)
        exact = function(*map(_exact, args), **{k: _exact(v) for k, v in options.items()})
        if name in SHAPE:
            digits = function(*map(_digits, args), **{k: _digits(v) for k, v in options.items()})
            result = _regroup(value, exact, digits)
        else:
            traced = [a for a in (*args, *options.values()) if is_traced(a)]
            result = finish(f"np.{name}", [item_of(a) for a in traced], value, exact, elementwise=False)
        return result if out is None else _store(out, result)
    result = restart(value, f"np.{name}")
    return result if out is None else _store(out, result)


def _digits(value):
    if is_traced(value) or (isinstance(value, np.ndarray) and value.dtype.kind == "f"):
        return item_of(value).digits
    if type(value) in (float, *FLOATS):
        return state.trace.exact.full(type(value))
    if type(value) in (list, tuple):
        return type(value)(_digits(v) for v in value)
    return value


def _regroup(value, exact, digits):
    if isinstance(value, tuple | list):
        return type(value)(_regroup(*three) for three in zip(value, exact, digits, strict=True))
    if value.dtype.type not in FLOATS:
        return value
    exact = state.trace.exact.lift(exact)
    return wrap(Item(value, exact, np.asarray(digits, dtype=float)))


class _Scalar:
    """The methods of the float types below. The real number is in `_item.plain`."""

    def __new__(cls, item: Item):
        self = cls.__base__.__new__(cls, item.plain)
        self._item = item
        return self

    def __array_ufunc__(self, ufunc, method, *inputs, **options):
        return ufunc_call(ufunc, method, inputs, options)

    def __array_function__(self, function, types, args, options):
        return array_function(function, args, options)

    def __float__(self):
        value = float(self._item.plain)
        if state.trace is not None:
            place = state.trace.place("float")
            state.trace.floats[id(value)] = [value, replace(self._item, plain=value), False, place]
        return value

    def __repr__(self):
        return repr(self._item.plain)

    def __str__(self):
        return str(self._item.plain)

    def __hash__(self):
        return hash(self._item.plain)

    def __bool__(self):
        return bool(self._item.plain)

    def __divmod__(self, other):
        return self // other, self % other

    def __rdivmod__(self, other):
        return other // self, other % self

    def __round__(self, digits=None):
        return round(self._item.plain) if digits is None else _round(self, digits)

    def __reduce__(self):
        return type(self._item.plain), (float(self._item.plain),)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def item(self):
        return wrap(replace(self._item, plain=float(self._item.plain)))

    def _reduced(self, *args, **options):
        return self

    sum = mean = max = min = prod = conjugate = conj = copy = _reduced

    @property
    def T(self):
        return self

    @property
    def real(self):
        return self

    def astype(self, dtype, **options):
        return _cast(self, np.dtype(dtype))

    def __pow__(self, other, modulus=None):
        return _operate("power", operator.pow, (self, other))


def _operate(name: str, function, values: tuple):
    if not all(isinstance(v, int | float | np.number | np.bool_ | np.ndarray) for v in values):
        return NotImplemented
    if any(isinstance(v, np.ndarray) for v in values):
        return ufunc_call(getattr(np, name), "__call__", values, {})
    return apply(name, values, function)


def _add_operators() -> None:
    names = {
        "add": "add", "sub": "subtract", "mul": "multiply", "truediv": "divide", "floordiv": "floor_divide",
        "mod": "remainder", "pow": "power",
    }  # fmt: skip
    for short, name in names.items():
        function = getattr(operator, short)

        def forward(self, other, name=name, function=function):
            return _operate(name, function, (self, other))

        def backward(self, other, name=name, function=function):
            return _operate(name, function, (other, self))

        if short != "pow":
            setattr(_Scalar, f"__{short}__", forward)
        setattr(_Scalar, f"__r{short}__", backward)
    for short, name in {"neg": "negative", "pos": "positive", "abs": "absolute"}.items():

        def single(self, name=name, short=short):
            return apply(name, (self,), getattr(operator, short))

        setattr(_Scalar, f"__{short}__", single)
    pairs = {"lt": "less", "le": "less_equal", "gt": "greater", "ge": "greater_equal", "eq": "equal", "ne": "not_equal"}
    for short, name in pairs.items():

        def order(self, other, name=name, short=short):
            if not isinstance(other, int | float | np.number | np.bool_ | np.ndarray):
                return NotImplemented
            return compare(name, (self, other), getattr(operator, short))

        setattr(_Scalar, f"__{short}__", order)


_add_operators()


def _scalar_type(base: type) -> type:
    """A subclass with one parent only: NumPy 2 crashes on float types that have a second one."""
    methods = {k: v for k, v in vars(_Scalar).items() if k not in ("__dict__", "__weakref__")}
    return type(f"Traced{base.__name__.capitalize()}", (base,), methods)


Traced64, Traced32, Traced16 = map(_scalar_type, FLOATS)
SCALARS = {float: Traced64, np.float64: Traced64, np.float32: Traced32, np.float16: Traced16}
TracedScalar = (Traced64, Traced32, Traced16)


class Traced(np.ndarray):
    """A float array with its exact twin. Slices share memory in both."""

    _item: Item | None = None

    def __array_finalize__(self, source):
        self._item = None

    def __array_ufunc__(self, ufunc, method, *inputs, **options):
        return ufunc_call(ufunc, method, inputs, options)

    def __array_function__(self, function, types, args, options):
        return array_function(function, args, options)

    def __getitem__(self, index):
        own, index = item_of(self), plain(index)
        value = own.plain[index]
        exact, digits = own.exact[index], own.digits[index]
        return wrap(replace(own, plain=value, exact=exact, digits=np.asarray(digits)))

    def __setitem__(self, index, value):
        if self._item is None:
            self._item = item_of(self)
        _write(self, plain(index), item_of(_gather(value)))

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __repr__(self):
        return repr(self.view(np.ndarray))

    def __str__(self):
        return str(self.view(np.ndarray))

    def __float__(self):
        return float(self.reshape(-1)[0]) if self.size == 1 else float(self.view(np.ndarray))

    def __reduce__(self):
        return self.view(np.ndarray).__reduce__()

    def __deepcopy__(self, memo):
        return self.copy()

    @property
    def T(self):
        return np.transpose(self)

    @property
    def real(self):
        return self

    @property
    def flat(self):
        return iter(self.reshape(-1))

    def item(self, *index):
        return self.reshape(-1)[index[0] if index else 0].item() if len(index) < 2 else self[index].item()

    def tolist(self):
        return [v.item() if isinstance(v, TracedScalar) else v.tolist() for v in self]

    def astype(self, dtype, **options):
        return _cast(self, np.dtype(dtype))

    def reshape(self, *shape, **options):
        return np.reshape(self, shape[0] if len(shape) == 1 else shape, **options)

    def transpose(self, *axes):
        return np.transpose(self, (axes[0] if len(axes) == 1 else axes) or None)

    def flatten(self, order="C"):
        return np.ravel(self, order=order).copy()

    def copy(self, order="C"):
        return np.copy(self, order=order)

    def fill(self, value):
        self[...] = value

    def sort(self, axis=-1, **options):
        self[...] = np.sort(self, axis=axis)

    def round(self, decimals=0, out=None):
        return _round(self, decimals)


def _add_methods() -> None:
    """Methods that do the same as the NumPy function of that name."""
    for name in ("clip", "cumprod", "cumsum", "diagonal", "dot", "max", "mean", "min", "prod", "ptp", "ravel", "repeat",
                 "squeeze", "std", "sum", "swapaxes", "take", "trace", "var"):  # fmt: skip

        def method(self, *args, name=name, **options):
            return array_function(getattr(np, name), (self, *args), options)

        setattr(Traced, name, method)


def _gather(value):
    """A list that holds traced numbers becomes one traced array."""
    if type(value) not in (list, tuple) or not _holds_scalar(value):
        return value
    items = np.array([[plain(v), item_of(v).exact, item_of(v).digits] for v in _leaves(value)], dtype=object)
    shape = np.shape(plain(value))
    values = np.array(plain(value))
    return wrap(Item(values, items[:, 1].reshape(shape), items[:, 2].astype(float).reshape(shape)))


def _holds_scalar(value) -> bool:
    return any(is_traced(v) and np.ndim(v) == 0 if type(v) not in (list, tuple) else _holds_scalar(v) for v in value)


def _leaves(value):
    for v in value:
        if type(v) in (list, tuple) or isinstance(v, np.ndarray):
            yield from _leaves(v)
        else:
            yield v


def _cast(value, dtype):
    own = item_of(value)
    if dtype.type not in FLOATS:
        return np.asarray(own.plain).astype(dtype)[()]
    result = np.asarray(own.plain).astype(dtype)
    exact = np.array(own.exact, dtype=object) if result.ndim else own.exact
    if result.dtype == np.asarray(own.plain).dtype:
        return wrap(replace(own, plain=result, exact=exact, digits=own.digits.copy()))
    return finish(f"to {dtype.name}", [own], result if result.ndim else result[()], exact)


def _round(value, decimals=0, out=None):
    own, exact = item_of(value), state.trace.exact
    scale = exact.mp.mpf(10) ** int(decimals)
    result = np.round(own.plain, decimals) if type(own.plain) is not float else round(own.plain, decimals)
    return finish("round", [own], result, exact.array["rint"](own.exact * scale) / scale)


def _sort(a, axis=-1, **options):
    own = item_of(a)
    if axis is None:
        return _sort(np.ravel(a))
    order = np.argsort(own.plain, axis=axis, kind="stable")
    return wrap(Item(*(np.take_along_axis(part, order, axis) for part in (own.plain, own.exact, own.digits))))


def _extreme(name: str):
    def function(a, axis=None, out=None, **options):
        if out is not None or set(options) - {"keepdims"}:
            return NotImplemented
        keep = options.get("keepdims", False)
        return ufunc_call(getattr(np, name), "reduce", (_gather(a),), {"axis": axis, "keepdims": keep is True})

    return function


def _var(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, root=False, **options):
    options = {k: v for k, v in options.items() if v is not np._NoValue}
    if out is not None or options or dtype is not None:
        return NotImplemented
    own, exact = item_of(a), state.trace.exact
    keep, name = keepdims is True, "std" if root else "var"
    away = own.exact - np.mean(own.exact, axis=axis, keepdims=True)
    result = np.sum(away * away, axis=axis, keepdims=keep)
    count = own.plain.size // max(1, np.size(result))
    result = exact.array["divide"](result, count - ddof)
    if root:
        result = exact.array["sqrt"](result)
    return finish(f"np.{name}", [own], getattr(np, name)(own.plain, axis=axis, ddof=ddof, keepdims=keep), result, False)


def _std(*args, **options):
    return _var(*args, root=True, **options)


def _median(a, axis=None, **options):
    if options or axis is not None:
        return NotImplemented
    ordered = np.sort(np.ravel(a))
    half = len(ordered) // 2
    return ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2


def _norm(x, ord=None, axis=None, keepdims=False):
    if ord not in (None, 2, "fro") or (ord == 2 and np.ndim(x) > 1 and axis is None):
        return NotImplemented
    own, exact = item_of(x), state.trace.exact
    total = np.sum(own.exact * own.exact, axis=axis, keepdims=keepdims)
    value = np.linalg.norm(own.plain, ord=ord, axis=axis, keepdims=keepdims)
    return finish("np.linalg.norm", [own], value, exact.array["sqrt"](total), False)


def _linear(name: str):
    def function(a, b=None):
        own = item_of(a)
        if own.plain.ndim != 2:
            return NotImplemented
        right = item_of(b) if b is not None else item_of(np.eye(len(own.plain)))
        solution, determinant = state.trace.exact.solve(own.exact, right.exact)
        value = getattr(np.linalg, name)(*(i.plain for i in ([own] if b is None else [own, right])))
        exact = determinant if name == "det" else solution
        return finish(f"np.linalg.{name}", [own] if b is None else [own, right], value, exact, False)

    return function


def _ptp(a, axis=None, **options):
    return NotImplemented if options else np.max(a, axis=axis) - np.min(a, axis=axis)


SPECIAL = {
    "amax": _extreme("maximum"), "max": _extreme("maximum"), "amin": _extreme("minimum"), "min": _extreme("minimum"),
    "around": _round, "round": _round, "det": _linear("det"), "inv": _linear("inv"), "solve": _linear("solve"),
    "median": _median, "norm": _norm, "ptp": _ptp, "sort": _sort, "std": _std, "var": _var,
}  # fmt: skip
_add_methods()
