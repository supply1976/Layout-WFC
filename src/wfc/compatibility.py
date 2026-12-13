"""Application-independent sparse adjacency tables and explicit rule builders."""

from collections import defaultdict
from dataclasses import dataclass, field
import json
from typing import Mapping, Protocol

import numpy as np
from scipy import sparse

from .archives import open_npz
from .patterns import freeze_metadata, metadata_dict
from .validation import positive_int, validate_grid

UP, RIGHT, DOWN, LEFT = range(4)
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
OPPOSITE = (DOWN, LEFT, UP, RIGHT)
SCHEMA_VERSION = 2


def edge(array, direction, overlap):
    oy, ox = overlap
    if direction == UP:
        return array[:oy]
    if direction == DOWN:
        return array[array.shape[0] - oy:]
    if direction == LEFT:
        return array[:, :ox]
    return array[:, array.shape[1] - ox:]


def matrices_from_signatures(library, signature):
    """Build reciprocal CSR adjacency for rules expressed as matching edge keys."""
    matrices = [None] * 4
    for direction in (UP, RIGHT):
        groups = defaultdict(list)
        for j, pattern in enumerate(library.patterns):
            groups[signature(pattern, OPPOSITE[direction])].append(j)
        groups = {key: np.asarray(values, dtype=np.int32) for key, values in groups.items()}
        empty = np.empty(0, dtype=np.int32)
        rows = [groups.get(signature(p, direction), empty) for p in library.patterns]
        indptr = np.zeros(library.K + 1, dtype=np.int64)
        np.cumsum([len(row) for row in rows], out=indptr[1:])
        indices = np.concatenate(rows)
        matrix = sparse.csr_matrix(
            (np.ones(len(indices), dtype=bool), indices, indptr),
            shape=(library.K, library.K),
        )
        matrices[direction] = matrix
        matrices[OPPOSITE[direction]] = matrix.T.tocsr()
    return tuple(matrices)


class CompatibilityRule(Protocol):
    name: str
    version: int
    parameters: Mapping

    def build(self, library):
        """Return four reciprocal adjacency matrices for this ordered library."""
        ...


class OverlapRule:
    """Exact equality of all channels in the overlapping patch regions."""

    name = "overlap"
    version = 1
    parameters = {}

    def build(self, library):
        return matrices_from_signatures(
            library, lambda p, d: edge(p, d, library.overlap).tobytes(),
        )


def rule_identity(rule):
    return dict(name=rule.name, version=rule.version, parameters=metadata_dict(rule.parameters))


def build_compatibility(library, rule=None):
    rule = OverlapRule() if rule is None else rule
    return CompatibilityTable(
        rule.build(library), library.fingerprint,
        rule.name, rule.version, rule.parameters,
    )


@dataclass(frozen=True, eq=False)
class CompatibilityTable:
    """T[d][i, j] means token j may be in direction d from token i.

    A bare table can be passed directly to any solver. A library fingerprint is
    required only when binding it to patches for reconstruction or persistence.
    """

    matrices: tuple
    fingerprint: str | None = None
    rule_name: str = "custom"
    rule_version: int = 1
    rule_parameters: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if len(self.matrices) != 4:
            raise ValueError("compatibility requires four matrices")
        shape = self.matrices[0].shape
        if len(shape) != 2 or shape[0] == 0 or shape[0] != shape[1]:
            raise ValueError("compatibility matrices must be nonempty and square")
        if not isinstance(self.rule_name, str) or not self.rule_name:
            raise ValueError("rule_name must be a nonempty string")
        positive_int(self.rule_version, "rule_version")
        if self.fingerprint is not None and not isinstance(self.fingerprint, str):
            raise ValueError("fingerprint must be a string or None")
        matrices = []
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
        object.__setattr__(self, "rule_version", int(self.rule_version))
        object.__setattr__(self, "rule_parameters", freeze_metadata(self.rule_parameters))

    @property
    def K(self):
        return self.matrices[0].shape[0]

    @property
    def rule(self):
        return dict(
            name=self.rule_name, version=self.rule_version,
            parameters=metadata_dict(self.rule_parameters),
        )

    def validate_library(self, library):
        if self.fingerprint != library.fingerprint or self.K != library.K:
            raise ValueError("compatibility does not match the ordered patches/layout; rebuild it")

    def neighbors(self, direction, token):
        matrix = self.matrices[direction]
        return matrix.indices[matrix.indptr[token]:matrix.indptr[token + 1]]

    def validate_grid(self, grid):
        grid = validate_grid(grid, self.K)
        for direction, source, target in (
            (RIGHT, grid[:, :-1], grid[:, 1:]),
            (DOWN, grid[:-1], grid[1:]),
        ):
            if source.size and not np.all(np.asarray(
                self.matrices[direction][source.ravel(), target.ravel()]
            )):
                raise ValueError("grid contains incompatible adjacent patterns")

    def save(self, path):
        metadata = dict(
            version=SCHEMA_VERSION, fingerprint=self.fingerprint, K=self.K,
            rule=self.rule,
        )
        payload = {"metadata": np.array(json.dumps(metadata, allow_nan=False))}
        for d, matrix in enumerate(self.matrices):
            payload[f"indices_{d}"] = matrix.indices
            payload[f"indptr_{d}"] = matrix.indptr
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path, library=None, rule=None):
        try:
            with open_npz(path) as data:
                metadata = json.loads(str(data["metadata"].item()))
                if metadata["version"] != SCHEMA_VERSION:
                    raise ValueError("unsupported compatibility version; rebuild the table")
                k = positive_int(metadata["K"], "cached token count")
                if rule is not None and metadata["rule"] != rule_identity(rule):
                    raise ValueError("cached compatibility rule does not match; rebuild it")
                if library is not None and (
                    metadata["fingerprint"] != library.fingerprint or k != library.K
                ):
                    raise ValueError("compatibility does not match the ordered patches/layout; rebuild it")
                matrices = []
                for d in range(4):
                    indices, indptr = data[f"indices_{d}"], data[f"indptr_{d}"]
                    if (
                        indices.ndim != 1 or indptr.shape != (k + 1,)
                        or indices.dtype.kind not in "iu" or indptr.dtype.kind not in "iu"
                    ):
                        raise ValueError("invalid CSR arrays")
                    if (
                        indptr[0] != 0 or indptr[-1] != len(indices)
                        or np.any(indptr[1:] < indptr[:-1])
                        or np.any(indices < 0) or np.any(indices >= k)
                    ):
                        raise ValueError("invalid CSR indices or offsets")
                    matrices.append(sparse.csr_matrix(
                        (np.ones(len(indices), dtype=bool), indices, indptr), shape=(k, k),
                    ))
                spec = metadata["rule"]
                return cls(
                    tuple(matrices), metadata["fingerprint"],
                    spec["name"], spec["version"], spec["parameters"],
                )
        except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid compatibility archive; rebuild the table") from exc
