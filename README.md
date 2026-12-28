# Digitleak

Find the line where a NumPy calculation loses its correct digits.

Floats hold about 16 digits, but a formula that is right on paper can throw most of them away without a warning. This is the relativistic kinetic energy of a 1,500 kg car at 30 m/s. The answer is 675,000 joules, and NumPy says 688,495:

```console
$ digitleak physics.py kinetic_energy 1500.0 30.0
kinetic_energy: 1.7 correct digits, 10 wanted
    got    np.float64(688494.8981249519)
    exact  np.float64(675000.0000000051)

physics.py:11: 16.0 correct digits go in, 1.7 come out
    return (gamma - 1) * mass * LIGHT**2
            ^^^^^^^^^
    1.000000000000005 - 1
    The two numbers nearly cancel, and what is left is mostly their earlier rounding errors.

With only this step done exactly, the result has 16.0 correct digits.
```

Digitleak runs your function next to an exact copy of every number, counts the correct digits of the result, and then proves which steps are to blame: it repairs steps one at a time and runs the function again, until only the ones that matter are left. A loss that cannot be seen in the result is not reported.

## Install

Python 3.11 or newer.

```bash
git clone https://github.com/sheikhabdullah-dev/digitleak
cd digitleak
python3 -m venv .venv
.venv/bin/pip install .
cd examples
../.venv/bin/digitleak physics.py kinetic_energy 1500.0 30.0
```

## Use

In a test:

```python
from digitleak import assert_accurate


def test_energy():
    assert_accurate(kinetic_energy, 1500.0, 30.0, digits=10)
```

In a notebook or script:

```python
from digitleak import check

report = check(kinetic_energy, 1500.0, 30.0)
print(report)  # the text above
report.digits  # 1.7
report.result  # 688494.89..., what the function returned
report.exact  # 675000.0..., what it should have returned
report.leaks  # the steps that lose the digits
```

On the command line, arguments are Python expressions, and `np` and `math` can be used:

```bash
digitleak stats.py variance "np.array([1e8 + 1, 1e8 + 2, 1e8 + 3])" --digits 8
```

The exit code is 0 for enough digits, 1 for too few, and 2 if the file, the function or an argument cannot be read. The default is 10 digits, or 4 for `float32`. For a result that should be zero, digits have no meaning; `near_zero=1e-12` (or `--near-zero 1e-12`) says which error is fine.

For known patterns the report names a better formula, such as `np.expm1(x)` for `exp(x) - 1`. It does so only after trying it on the numbers at hand.

## What is followed

- Floats, `float16`, `float32` and `float64` arrays, lists and dicts of them, the constants in your code, and the functions and constants of the same module.
- `+ - * / ** // %`, comparisons, 50 NumPy functions that work element by element, sums, products, means, `var`, `std`, `dot`, `@`, `einsum`, `cumsum`, `sort`, `median`, `linalg.solve`, `inv`, `det` and `norm`, indexing, slicing, writing into arrays, and everything that only moves numbers around, such as `reshape` and `concatenate`.
- The `math` module and the built-in `sum`.

Anything else still runs, for example `np.fft.fft`. Its result counts as exact from there on, and the report says so in a note.

## How sure is it?

- The exact copy has 50 digits at first, and the precision doubles until two runs agree on every step on the way. That matters: with 50 or even 100 digits, some recurrences settle on the same wrong answer.
- 264 random programs and 28 array calculations are compared with Python's `Fraction`, which shares no code with this tool: the exact value and the digit count have to match.
- Run on every doctest example of [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python) (commit 9059f70, 28 December 2026) that returns floats: 1,055 calls, of which 873 could be followed. 869 have at least 10 correct digits. Two others should be exactly zero. The last two are `relativistic_kinetic_energy`: for 10 kg at 10 m/s it returns 598.69 joules, a number that its documentation repeats, and the right answer is 500.

## Limits

- The inputs count as exact, and so does the formula. The error of a method, such as a step size that is too large, is not a rounding error and is not shown.
- Integers are not followed. Pass `5.0`, not `5`.
- Compiled code outside NumPy, complex numbers and objects with float attributes are not followed.
- It is slow: a loop in Python takes a few thousand times longer, and an array of 100,000 numbers takes a few seconds. Use small inputs.
- The function runs many times, so it should not write files or change global state.

## Related tools

- [PyTracer](https://github.com/yohanchatelain/pytracer) adds random noise to Python code and measures how much the results move. It covers whole applications, and needs special builds of the libraries.
- [Herbie](https://github.com/herbie-fp/herbie) takes one formula and searches for a more accurate one. The two go well together: Digitleak finds the line, Herbie can rewrite it.
- [Herbgrind](https://github.com/uwplse/herbgrind) and [FPSanitizer](https://github.com/rutgers-apl/fpsanitizer) do a similar job for compiled programs.

## Tests

```bash
.venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest
```

## License

MIT
