"""Select varied squish motifs while retaining every exact dimension constraint."""

from dataclasses import dataclass

import numpy as np

from ..filters import CandidateAssessment
from ..validation import pair, positive_int
from .squish import SquishOutputAdapter, validate_squish_library


@dataclass(frozen=True)
class SquishDiversityFilter:
    """Minimum distinct motif rows/columns and optional exact motif uniqueness.

    These are acceptance criteria, not new sampling weights or relaxed rules.
    Rotated, reflected, or translated motifs are not treated as duplicates.
    """

    min_distinct_rows: int = 1
    min_distinct_cols: int = 1
    unique_motifs: bool = False

    def __post_init__(self):
        for name in ("min_distinct_rows", "min_distinct_cols"):
            object.__setattr__(self, name, positive_int(getattr(self, name), name))
        if not isinstance(self.unique_motifs, (bool, np.bool_)):
            raise ValueError("unique_motifs must be True or False")

    @property
    def description(self):
        return (
            f"squish motif: distinct rows >= {self.min_distinct_rows}, "
            f"distinct columns >= {self.min_distinct_cols}, "
            f"unique motifs = {bool(self.unique_motifs)}"
        )

    def prepare(self, library, output_size):
        validate_squish_library(library)
        h, w = pair(output_size, "output_size")
        h, w = positive_int(h, "H"), positive_int(w, "W")
        ny, nx = library.patch_size
        rows, cols = h + ny - 3, w + nx - 3
        for name, count, length, other in (
            ("min_distinct_rows", self.min_distinct_rows, rows, cols),
            ("min_distinct_cols", self.min_distinct_cols, cols, rows),
        ):
            # A binary row of length C has at most 2**C distinct values.
            # bit_length avoids constructing huge integers for large outputs.
            if count > length or (count - 1).bit_length() > other:
                raise ValueError(f"{name}={count} is impossible for a {rows}x{cols} binary motif")
        adapter = SquishOutputAdapter()
        seen = set()

        def assess(grid):
            # Reconstruction also checks agreement of all interior dimension
            # IDs. Crop exactly the wildcard border excluded from diversity counts.
            encoded = adapter.reconstruct(library, grid)
            motif = encoded[1:-1, 1:-1, 0].astype(np.uint8)
            distinct_rows = np.unique(motif, axis=0).shape[0]
            distinct_cols = np.unique(motif, axis=1).shape[1]
            details = f"distinct motif rows={distinct_rows}, columns={distinct_cols}"
            if distinct_rows < self.min_distinct_rows or distinct_cols < self.min_distinct_cols:
                return CandidateAssessment(False, f"{details}; below requested minimum")
            if self.unique_motifs:
                signature = (motif.shape, motif.tobytes())
                if signature in seen:
                    return CandidateAssessment(False, f"{details}; duplicate accepted motif")
                seen.add(signature)
            return CandidateAssessment(True, details)

        return assess
