"""Sparse, mode-aware adjacency construction and validated persistence."""

from collections import defaultdict
from dataclasses import dataclass
import json

import numpy as np
from scipy import sparse

from .patterns import PatternLibrary

# All coordinates throughout the package are (y, x).
UP, RIGHT, DOWN, LEFT = range(4)
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
OPPOSITE = (DOWN, LEFT, UP, RIGHT)
SCHEMA_VERSION = 1


def _edge(array, direction, overlap):
    oy, ox = overlap
    if direction == UP:
        return array[:oy]
    if direction == DOWN:
        return array[array.shape[0] - oy:]
    if direction == LEFT:
        return array[:, :ox]
    return array[:, array.shape[1] - ox:]


def _signature(pattern, direction, library):
    if library.mode == "png":
        return (_edge(pattern, direction, library.overlap).tobytes(),)
    motif = _edge(pattern[..., 0], direction, library.overlap).tobytes()
    inner = pattern[1:-1, 1:-1, 1:]
    overlap = tuple(o - 2 for o in library.overlap)
    if direction in (UP, DOWN) and overlap[0] == 0:
        dimensions = inner[..., 1]  # vertical neighbors share widths
    elif direction in (LEFT, RIGHT) and overlap[1] == 0:
        dimensions = inner[..., 0]  # horizontal neighbors share heights
    else:
        dimensions = _edge(inner, direction, overlap)
    return motif, dimensions.tobytes()


@dataclass(frozen=True, eq=False)
class CompatibilityTable:
    """T[d][i, j] means token j may be in direction d from token i."""

    matrices: tuple
    fingerprint: str

    def __post_init__(self):
        if len(self.matrices) != 4:
            raise ValueError("compatibility requires four matrices")
        matrices = []
        shape = self.matrices[0].shape
        if len(shape) != 2 or shape[0] == 0 or shape[0] != shape[1]:
            raise ValueError("compatibility matrices must be nonempty and square")
        for matrix in self.matrices:
            if matrix.shape != shape:
                raise ValueError("compatibility matrices must have identical shapes")
            matrix = sparse.csr_matrix(matrix, dtype=bool, copy=True)
            matrix.check_format(full_check=True)
            matrix.eliminate_zeros()
            matrix.sum_duplicates()
            matrix.sort_indices()
            matrices.append(matrix)
        for d in (UP, RIGHT):
            if (matrices[d] != matrices[OPPOSITE[d]].T).nnz:
                raise ValueError("compatibility must be reciprocal in opposite directions")
        for matrix in matrices:
            for array in (matrix.data, matrix.indices, matrix.indptr):
                array.setflags(write=False)
        object.__setattr__(self, "matrices", tuple(matrices))

    @classmethod
    def build(cls, library: PatternLibrary):
        matrices = [None] * 4
        # Reverse adjacency is exactly the transpose: only build two directions.
        for direction in (UP, RIGHT):
            groups = defaultdict(list)
            for j, pattern in enumerate(library.patterns):
                groups[_signature(pattern, OPPOSITE[direction], library)].append(j)
            groups = {key: np.asarray(values, dtype=np.int32) for key, values in groups.items()}
            empty = np.empty(0, dtype=np.int32)
            rows = [
                groups.get(_signature(p, direction, library), empty)
                for p in library.patterns
            ]
            indptr = np.zeros(library.K + 1, dtype=np.int64)
            np.cumsum([len(row) for row in rows], out=indptr[1:])
            indices = np.concatenate(rows)
            matrix = sparse.csr_matrix(
                (np.ones(len(indices), dtype=bool), indices, indptr),
                shape=(library.K, library.K),
            )
            matrices[direction] = matrix
            matrices[OPPOSITE[direction]] = matrix.T.tocsr()
        return cls(tuple(matrices), library.fingerprint)

    def validate_library(self, library):
        if (
            self.fingerprint != library.fingerprint
            or self.matrices[0].shape != (library.K, library.K)
        ):
            raise ValueError("compatibility does not match the ordered patterns/settings; rebuild it")

    def neighbors(self, direction, token):
        matrix = self.matrices[direction]
        return matrix.indices[matrix.indptr[token]:matrix.indptr[token + 1]]

    def validate_grid(self, grid):
        grid = np.asarray(grid)
        k = self.matrices[0].shape[0]
        if (
            grid.ndim != 2 or 0 in grid.shape
            or not np.issubdtype(grid.dtype, np.integer)
            or np.any(grid < 0) or np.any(grid >= k)
        ):
            raise ValueError("grid must be a nonempty integer matrix of valid token IDs")
        for direction, source, target in (
            (RIGHT, grid[:, :-1], grid[:, 1:]),
            (DOWN, grid[:-1], grid[1:]),
        ):
            if source.size and not np.all(np.asarray(
                self.matrices[direction][source.ravel(), target.ravel()]
            )):
                raise ValueError("grid contains incompatible adjacent patterns")

    def save(self, path):
        metadata = {
            "version": SCHEMA_VERSION, "fingerprint": self.fingerprint,
            "K": self.matrices[0].shape[0],
        }
        payload = {"metadata": np.array(json.dumps(metadata))}
        for d, matrix in enumerate(self.matrices):
            payload[f"indices_{d}"] = matrix.indices
            payload[f"indptr_{d}"] = matrix.indptr
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path, library):
        try:
            archive = np.load(path, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ValueError("compatibility must be an NPZ archive; rebuild the table")
            with archive as data:
                if "metadata" not in data:
                    raise ValueError("legacy compatibility format; rebuild the table")
                metadata = json.loads(str(data["metadata"].item()))
                if metadata["version"] != SCHEMA_VERSION:
                    raise ValueError("unsupported compatibility version; rebuild the table")
                if (
                    metadata["fingerprint"] != library.fingerprint
                    or metadata["K"] != library.K
                ):
                    raise ValueError("compatibility does not match the ordered patterns/settings; rebuild it")
                matrices = []
                for d in range(4):
                    indices, indptr = data[f"indices_{d}"], data[f"indptr_{d}"]
                    if (
                        indices.ndim != 1 or indptr.shape != (library.K + 1,)
                        or indices.dtype.kind not in "iu" or indptr.dtype.kind not in "iu"
                    ):
                        raise ValueError("invalid CSR arrays")
                    if (
                        indptr[0] != 0 or indptr[-1] != len(indices)
                        or np.any(indptr[1:] < indptr[:-1])
                        or np.any(indices < 0) or np.any(indices >= library.K)
                    ):
                        raise ValueError("invalid CSR indices or offsets")
                    matrices.append(sparse.csr_matrix(
                        (np.ones(len(indices), dtype=bool), indices, indptr),
                        shape=(library.K, library.K),
                    ))
                return cls(tuple(matrices), metadata["fingerprint"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid compatibility archive; rebuild the table") from exc
