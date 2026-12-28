"""Find the line where a NumPy calculation loses its correct digits."""

from digitleak.report import AccuracyError, Report, assert_accurate, check

__version__ = "0.1.0"
__all__ = ["AccuracyError", "Report", "assert_accurate", "check"]
