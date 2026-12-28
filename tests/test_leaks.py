"""Known failing formulas: is the right line blamed, and is a good version left alone?"""

import inspect
import math
from math import exp, sqrt

import numpy as np
import pytest

import digitleak
from digitleak import AccuracyError, assert_accurate, check
from digitleak.cli import main


def blamed(report) -> list[str]:
    """The source text of each blamed step."""
    found = []
    for step in report.leaks:
        place = step.place
        assert place.line == place.end_line
        found.append(place.source()[place.column : place.end_column])
    return found


def variance(x):
    squares = np.mean(x**2)
    return squares - np.mean(x) ** 2


def quadratic(a, b, c):
    root = sqrt(b * b - 4 * a * c)
    return (-b + root) / (2 * a)


def one_minus_cos(x):
    return (1 - np.cos(x)) / x**2


def softplus_bad(x):
    return np.log(1 + np.exp(-x))


def log_sum_exp(x):
    return np.log(np.sum(np.exp(x)))


def difference_of_roots(x):
    return np.sqrt(x + 1) - np.sqrt(x)


def two_leaks(x, y):
    left = np.exp(x) - 1
    right = 1 - np.cos(y)
    return left / 1e-13 + right / 1e-13


def loop_sum(n):
    total = 0.0
    for _ in range(n):
        total += 0.1
    return total


BAD = [
    (variance, (np.array([1e8 + 1, 1e8 + 2, 1e8 + 4]),), ["squares - np.mean(x) ** 2"], "np.var"),
    (quadratic, (1.0, 1e8, 1.0), ["-b + root"], "(p - q*q) / (sqrt(p) + q)"),
    (one_minus_cos, (1e-6,), ["1 - np.cos(x)"], "np.sin(x / 2)"),
    (softplus_bad, (40.0,), ["np.log(1 + np.exp(-x))"], "np.log1p"),
    (log_sum_exp, (np.array([1000.0, 1001.0]),), ["np.log(np.sum(np.exp(x)))"], ""),
    (difference_of_roots, (1e15,), ["np.sqrt(x + 1) - np.sqrt(x)"], "sqrt(p) + sqrt(q)"),
    (two_leaks, (1e-13, 1e-7), ["np.exp(x) - 1", "1 - np.cos(y)"], "np.expm1"),
]


@pytest.mark.parametrize(("function", "inputs", "lines", "hint"), BAD)
def test_the_right_step_is_blamed(function, inputs, lines, hint):
    with np.errstate(over="ignore"):
        report = check(function, *inputs)
    assert not report.ok
    assert blamed(report) == lines
    assert report.repaired > 13
    assert hint in report.advice[0]


GOOD = [
    (lambda x: np.var(x), (np.array([1e8 + 1, 1e8 + 2, 1e8 + 4]),)),
    (lambda a, b, c: -2 * c / (b + sqrt(b * b - 4 * a * c)), (1.0, 1e8, 1.0)),
    (lambda x: 2 * np.sin(x / 2) ** 2 / x**2, (1e-6,)),
    (lambda x: np.log1p(np.exp(-x)), (40.0,)),
    (lambda x: x.max() + np.log(np.sum(np.exp(x - x.max()))), (np.array([1000.0, 1001.0]),)),
    (lambda x: 1 / (np.sqrt(x + 1) + np.sqrt(x)), (1e15,)),
    (lambda x: math.fsum([x] * 1000), (0.1,)),
]


@pytest.mark.parametrize(("function", "inputs"), GOOD)
def test_a_good_formula_is_left_alone(function, inputs):
    report = check(function, *inputs)
    assert report.digits > 14 and report.ok and not report.leaks


def test_a_harmless_cancellation_is_not_blamed():
    """x - y loses all its digits, but next to 1.0 nobody can see it."""
    assert check(lambda x: 1.0 + ((x + 1e-3) - x), 1e10).digits > 6
    report = check(lambda x: 1e6 + ((x + 1e-9) - x), 1e3)
    assert report.ok and not report.leaks


def test_only_the_steps_that_matter_are_blamed():
    def f(x, y):
        small = (x + 1e-9) - x  # loses everything, but is added to a large number
        return 1e12 * (np.exp(y) - 1) + small

    report = check(f, 1e3, 1e-9)
    assert blamed(report) == ["np.exp(y) - 1"]


def test_a_rewrite_is_only_offered_when_it_helps():
    """np.expm1 alone does not save this one, because the logarithm has lost its digits too."""

    def gain(rate, days):
        x = np.log(1 + rate) * days
        return np.exp(x) - 1

    advice = check(gain, 1e-11, 3.0).advice[0]
    assert "np.expm1(x)" in advice and "too few digits as well" in advice and "np.log1p(x)" in advice
    assert "Use" not in check(variance, np.array([1e8 + 1, 1e8 + 2, 1e8 + 4])).advice[0]


def test_a_sum_in_a_loop():
    report = check(loop_sum, 20000, digits=13)
    assert blamed(report) == ["total += 0.1"]
    assert "20000 runs" in report.advice[0] and "math.fsum" in report.advice[0]


@pytest.mark.parametrize("steps", [40, 80, 160])
def test_an_unstable_recurrence_needs_more_than_50_digits(steps):
    """Muller's recurrence goes to 5, but with any fixed number of digits it ends at 100."""

    def muller(n):
        x, y = 4.0, 4.25
        for _ in range(n):
            x, y = y, 108 - (815 - 1500 / x) / y
        return y

    report = check(muller, steps)
    assert report.result == pytest.approx(100) and report.exact == pytest.approx(5, abs=1e-6)
    assert report.digits < 1


def test_containers_and_options():
    def both(x, *, scale=1.0):
        return {"a": [x * scale, (x + 1e9) - 1e9], "n": 3}

    report = check(both, 0.1, scale=3.0)
    assert report.result == both(0.1, scale=3.0)
    assert report.exact["a"][1] == 0.1 and report.digits < 8
    assert blamed(report) == ["(x + 1e9) - 1e9"]


def test_writing_into_arrays_and_views():
    def fill(x):
        out = np.zeros((2, 3))
        out[0] = x
        row = out[1]
        row += x * 2
        row[1:] -= x[1:]
        out[0, 0], out[1, 0] = out[1, 2], 7.0
        return out

    x = np.array([0.1, 0.2, 0.3])
    report = check(fill, x)
    assert np.array_equal(report.result, fill(x)) and np.array_equal(report.exact[1], [7.0, 0.2, 0.3])
    assert not report.notes and report.digits > 15
    assert np.array_equal(x, [0.1, 0.2, 0.3])


def test_float_and_lists_keep_the_trail():
    def mixed(x):
        total = float(np.sum(x))
        return float(np.array([total, total + 1e9]).max()) - 1e9

    report = check(mixed, np.array([0.1, 0.2]))
    assert report.digits < 9 and not report.notes
    assert report.exact == pytest.approx(0.3, rel=1e-15)


def test_imported_names_are_followed_and_restored():
    def f(x):
        return exp(x) - 1

    before = (np.zeros, math.exp, exp, np.asarray)
    assert check(f, 1e-9).digits < 9
    assert before == (np.zeros, math.exp, exp, np.asarray)
    with pytest.raises(ZeroDivisionError):
        check(lambda x: x / (x - x), 1.0)
    assert before == (np.zeros, math.exp, exp, np.asarray) and check(f, 1.0).ok


def test_what_cannot_be_followed_is_said():
    report = check(lambda x: np.fft.ifft(np.fft.fft(x)).real, np.array([1.0, 2.0]))
    assert any("fft is not followed" in note for note in report.notes)
    report = check(lambda x: np.interp(0.5, [0.0, 1.0], x) * 2, np.array([1.0, 2.0]))
    assert any("np.interp is not followed" in note for note in report.notes)
    report = check(lambda x: 3, 1.0)
    assert report.digits is None and not report.ok and "nothing can be said" in str(report)


def test_a_comparison_that_goes_the_other_way():
    report = check(lambda x: x if x + 1.0 > x else x / 3, 1e16)
    assert any("goes the other way" in note for note in report.notes)


def test_a_random_function_is_noticed():
    generator = np.random.default_rng()
    assert any("random" in note for note in check(lambda x: x + generator.random(), 1.0).notes)


def test_float32_has_its_own_scale():
    x = np.array([1e4 + 1, 1e4 + 2], dtype=np.float32)
    report = check(variance, x)
    assert report.wanted == 4 and report.digits < 4 and report.result.dtype == np.float32
    assert check(np.var, x).digits > 6


def test_assert_accurate():
    assert assert_accurate(np.expm1, 1e-9) == np.expm1(1e-9)
    with pytest.raises(AccuracyError, match=r"np\.exp"):
        assert_accurate(lambda x: np.exp(x) - 1, 1e-9)
    assert_accurate(lambda x: np.exp(x) - 1, 1e-9, digits=5)


def test_the_report_marks_the_expression():
    text = str(check(one_minus_cos, 1e-6))
    lines = text.splitlines()
    shown = next(i for i, line in enumerate(lines) if "return (1 - np.cos(x))" in line)
    start = lines[shown].index("1 - np.cos(x)")
    assert lines[shown + 1] == " " * start + "^" * len("1 - np.cos(x)")
    assert f":{inspect.getsourcelines(one_minus_cos)[1] + 1}:" in text


def test_command_line(tmp_path, capsys):
    file = tmp_path / "gain.py"
    file.write_text("import numpy as np\ndef gain(x):\n    return np.exp(x) - 1\n")
    assert main([str(file), "gain", "1e-9"]) == 1
    assert "np.expm1(x)" in capsys.readouterr().out
    assert main([str(file), "gain", "1e-9", "--digits", "5"]) == 0
    assert main([str(file), "nothing"]) == 2
    assert main([str(file), "gain", "1e-9x"]) == 2
    assert main([str(file), "gain", "speed"]) == 2
    assert "cannot read the argument 'speed'" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stop:
        main([str(tmp_path / "absent.py"), "gain"])
    assert stop.value.code == 2
    with pytest.raises(SystemExit):
        main(["--version"])
    assert digitleak.__version__ in capsys.readouterr().out


SCALE = 1e9
TABLE = {"small": 0.1, "name": "x"}


def uses_globals(n):
    return (TABLE["small"] * n + SCALE) - SCALE


def test_constants_of_the_module_are_followed():
    report = check(uses_globals, 1)
    assert report.exact == 0.1 and report.digits < 9
    assert type(SCALE) is float and TABLE == {"small": 0.1, "name": "x"} and "sum" not in globals()


def test_the_builtin_sum():
    values = [0.1] * 10 + [1e16, 1.0, -1e16]
    report = check(lambda x: sum(x), values)
    assert report.result == sum(values) and not report.notes
    assert report.exact == 2.0


def test_a_result_that_should_be_zero():
    def turn(x):
        return np.array([np.sin(x) ** 2 + np.cos(x) ** 2 - 1, x])

    report = check(lambda x: np.sqrt(x) ** 2 - x, 2.0)
    assert (report.exact, report.digits, report.notes) == (0, 0, [])
    assert check(lambda x: np.sqrt(x) ** 2 - x, 4.0).ok
    report = check(turn, 0.7)
    assert report.exact[0] == 0
    assert check(turn, 0.7, near_zero=1e-15).ok


def test_methods_and_helpers_of_the_same_module():
    class Gain:
        rate = 1e-10

        def grow(self, x):
            return helper(x * self.rate) - 1.0

    report = check(Gain().grow, 1.0)
    assert blamed(report) == ["helper(x * self.rate) - 1.0"]


def helper(x):
    return math.exp(x)
