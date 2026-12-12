"""Reference WFC with explicit union-based constraint propagation."""

from collections import deque

import numpy as np

from .base import ContradictionError, WaveSolver
from .compatibility import DIRECTIONS, UP, RIGHT, DOWN, LEFT


class WFCSolver(WaveSolver):
    def _initialize(self, wave):
        H, W, _ = wave.shape
        supported = [np.diff(t.indptr) > 0 for t in self.compatibility.matrices]
        wave[1:] &= supported[UP]
        wave[:H - 1] &= supported[DOWN]
        wave[:, :W - 1] &= supported[RIGHT]
        wave[:, 1:] &= supported[LEFT]
        if not wave.any(axis=2).all():
            raise ContradictionError("no pattern has support at an initial cell")
        self._propagate(wave, zip(*np.where(~wave.all(axis=2))))

    def _supported(self, possible, direction):
        supported = np.zeros(self.lib.K, dtype=bool)
        for token in possible:
            supported[self.compatibility.neighbors(direction, token)] = True
        return supported

    def _propagate(self, wave, start_cells):
        H, W, _ = wave.shape
        queue = deque(start_cells)
        queued = set(queue)
        while queue:
            y, x = queue.popleft()
            queued.remove((y, x))
            possible = np.flatnonzero(wave[y, x])
            for direction, (dy, dx) in enumerate(DIRECTIONS):
                yy, xx = y + dy, x + dx
                if not (0 <= yy < H and 0 <= xx < W):
                    continue
                neighbor = wave[yy, xx]
                supported = self._supported(possible, direction)
                if np.any(neighbor & ~supported):
                    neighbor &= supported
                    if not neighbor.any():
                        raise ContradictionError(f"empty domain at ({yy}, {xx})")
                    if (yy, xx) not in queued:
                        queue.append((yy, xx))
                        queued.add((yy, xx))

    def _collapse(self, wave, state, y, x, choice):
        if not wave[y, x, choice]:
            raise ContradictionError(f"token {choice} has no support at ({y}, {x})")
        wave[y, x] = False
        wave[y, x, choice] = True
        self._propagate(wave, [(y, x)])
