"""Patch-based WFC with independent sources, rules, solvers, and output stages."""

from .applications.range_patterns import (
    RangeGeometry, RangeOutputAdapter, RangeRule, encode_squish, extract_squish, load_squish,
)
from .applications.diversity import RangeDiversityFilter
from .filters import CandidateAssessment, CandidateFilter
from .compatibility import CompatibilityTable, OverlapRule, build_compatibility
from .outputs import PixelOutputAdapter
from .patterns import PatternLibrary, extract_patches
from .pipeline import OutputError, generate, render_grids, render_saved_grids
from .solvers import (
    ContradictionError, InitialContradictionError, MRFSolver,
    WFCSolver, WFCSolverEnhanced, WFCSolverEnhanced2,
)
from .sources import (
    extract_sample, extract_png, load_grids, load_patches, load_png,
    reconstruct_input, save_grids, save_input_grid, save_patches,
)

__all__ = [
    "PatternLibrary", "extract_sample", "load_squish", "encode_squish", "extract_squish",
    "extract_patches", "load_png", "extract_png", "load_patches", "save_patches",
    "load_grids", "save_grids", "reconstruct_input", "save_input_grid", "CompatibilityTable",
    "OverlapRule", "RangeRule", "build_compatibility", "ContradictionError", "InitialContradictionError",
    "WFCSolver", "WFCSolverEnhanced", "WFCSolverEnhanced2", "MRFSolver",
    "PixelOutputAdapter", "RangeOutputAdapter", "RangeGeometry", "OutputError",
    "generate", "render_grids", "render_saved_grids",
    "CandidateAssessment", "CandidateFilter", "RangeDiversityFilter",
]
