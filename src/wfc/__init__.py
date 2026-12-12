"""Overlapping pixel WFC and encoded range-pattern synthesis."""

from .compatibility import CompatibilityTable
from .patterns import PatternLibrary
from .renderer import PNGRenderer, RangePatternRenderer
from .solvers import (
    ContradictionError,
    MRFSolver,
    WFCSolver,
    WFCSolverEnhanced,
    WFCSolverEnhanced2,
)

__all__ = [
    "PatternLibrary", "CompatibilityTable", "ContradictionError",
    "WFCSolver", "WFCSolverEnhanced", "WFCSolverEnhanced2", "MRFSolver",
    "PNGRenderer", "RangePatternRenderer",
]
