"""PNG-based WFC with extensible preparation, compatibility, and decoding."""

from .applications.squish import (
    SquishGeometry, SquishOutputAdapter, SquishWildcardRule,
    decode_squish, encode_squish, extract_squish, load_squish,
)
from .applications.diversity import SquishDiversityFilter
from .filters import CandidateAssessment, CandidateFilter
from .compatibility import CompatibilityTable, OverlapRule, build_compatibility
from .outputs import DecodedImage, PNGOutputAdapter, PixelOutputAdapter
from .patterns import PatternLibrary, extract_patches
from .pipeline import OutputError, generate, render_grids
from .solvers import (
    ContradictionError, InitialContradictionError, MRFSolver,
    WFCSolver, WFCSolverEnhanced, WFCSolverEnhanced2,
)
from .sources import extract_sample, extract_png, load_png, reconstruct_input
from .modes import RULES, RuleSpec

__all__ = [
    "PatternLibrary", "extract_sample", "load_squish", "encode_squish", "decode_squish", "extract_squish",
    "extract_patches", "load_png", "extract_png", "reconstruct_input", "CompatibilityTable",
    "OverlapRule", "SquishWildcardRule", "build_compatibility", "ContradictionError", "InitialContradictionError",
    "WFCSolver", "WFCSolverEnhanced", "WFCSolverEnhanced2", "MRFSolver",
    "DecodedImage", "PNGOutputAdapter", "PixelOutputAdapter", "SquishOutputAdapter", "SquishGeometry", "OutputError",
    "generate", "render_grids", "CandidateAssessment", "CandidateFilter", "SquishDiversityFilter",
    "RULES", "RuleSpec",
]
