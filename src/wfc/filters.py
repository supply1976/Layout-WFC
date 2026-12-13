"""Optional acceptance criteria for complete, compatible candidate grids."""

from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass(frozen=True)
class CandidateAssessment:
    accepted: bool
    details: str


class CandidateFilter(Protocol):
    @property
    def description(self) -> str:
        """Describe the acceptance criteria for logs and summaries."""

    def prepare(self, library, output_size) -> Callable:
        """Validate the request and return a fresh per-run grid assessor.

        The assessor receives compatible integer token grids and returns a
        CandidateAssessment. Filters never alter a candidate or its library.
        """
