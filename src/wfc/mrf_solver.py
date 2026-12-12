"""Greedy row-major sampling with explicit dead-end detection."""

import numpy as np

from .base import BaseSolver, ContradictionError
from .compatibility import DOWN, RIGHT


class MRFSolver(BaseSolver):
    def solve(self, H, W, seed=None, start_token=None):
        H, W, rng = self._validate_request(H, W, seed, start_token)
        grid = np.full((H, W), -1, dtype=np.int64)
        grid[0, 0] = (
            self._choose(np.arange(self.lib.K), rng)
            if start_token is None else start_token
        )
        for y in range(H):
            for x in range(W):
                if y == 0 and x == 0:
                    continue
                possible = np.ones(self.lib.K, dtype=bool)
                neighbors = (
                    (DOWN, grid[y - 1, x] if y else None),
                    (RIGHT, grid[y, x - 1] if x else None),
                )
                for direction, token in neighbors:
                    if token is not None:
                        supported = np.zeros(self.lib.K, dtype=bool)
                        supported[self.compatibility.neighbors(direction, token)] = True
                        possible &= supported
                allowed = np.flatnonzero(possible)
                if not allowed.size:
                    raise ContradictionError(f"greedy sampling reached a dead end at ({y}, {x})")
                # Retain uniform sampling after the frequency-weighted first cell.
                grid[y, x] = rng.choice(allowed)
        return self._finish(grid)
