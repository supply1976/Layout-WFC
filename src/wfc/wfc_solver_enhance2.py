"""WFC with AC-4 support counting and incremental ban propagation."""

from collections import deque

import numpy as np

from .base import ContradictionError, WaveSolver
from .compatibility import DIRECTIONS, OPPOSITE, UP, RIGHT, DOWN, LEFT


class WFCSolverEnhanced2(WaveSolver):
    def _initialize(self, wave):
        H, W, K = wave.shape
        # Boundary cells have no constraint in the outward direction.
        support = np.full((H, W, 4, K), np.iinfo(np.int32).max, dtype=np.int32)
        counts = [np.diff(t.indptr).astype(np.int32) for t in self.compatibility.matrices]
        support[1:, :, UP] = counts[UP]
        support[:H - 1, :, DOWN] = counts[DOWN]
        support[:, :W - 1, RIGHT] = counts[RIGHT]
        support[:, 1:, LEFT] = counts[LEFT]
        dead = np.any(support == 0, axis=2)
        wave[dead] = False
        if not wave.any(axis=2).all():
            raise ContradictionError("no pattern has support at an initial cell")
        queue = deque(
            (int(y), int(x), np.flatnonzero(dead[y, x]))
            for y, x in zip(*np.where(dead.any(axis=2)))
        )
        self._propagate(wave, support, queue)
        return support

    @staticmethod
    def _ban_unsupported(wave, support_slice, y, x, queue):
        removed = np.flatnonzero((support_slice == 0) & wave[y, x])
        if removed.size:
            wave[y, x, removed] = False
            if not wave[y, x].any():
                raise ContradictionError(f"empty domain at ({y}, {x})")
            queue.append((y, x, removed))

    def _propagate(self, wave, support, queue):
        H, W, _ = wave.shape
        while queue:
            y, x, removed = queue.popleft()
            for direction, (dy, dx) in enumerate(DIRECTIONS):
                yy, xx = y + dy, x + dx
                if not (0 <= yy < H and 0 <= xx < W):
                    continue
                counters = support[yy, xx, OPPOSITE[direction]]
                if removed.size <= 8:
                    for token in removed:
                        counters[self.compatibility.neighbors(direction, token)] -= 1
                else:
                    matrix = self.compatibility.matrices[direction]
                    lost = np.asarray(matrix[removed].sum(axis=0)).ravel()
                    counters -= lost.astype(np.int32)
                self._ban_unsupported(wave, counters, yy, xx, queue)

    def _collapse(self, wave, support, y, x, choice):
        if not wave[y, x, choice]:
            raise ContradictionError(f"token {choice} has no support at ({y}, {x})")
        wave[y, x] = False
        wave[y, x, choice] = True
        H, W, _ = wave.shape
        queue = deque()
        # No previous bans are pending. Replace each neighbor's support from this
        # cell directly, avoiding a sparse reduction over all discarded tokens.
        for direction, (dy, dx) in enumerate(DIRECTIONS):
            yy, xx = y + dy, x + dx
            if not (0 <= yy < H and 0 <= xx < W):
                continue
            counters = support[yy, xx, OPPOSITE[direction]]
            counters[:] = 0
            counters[self.compatibility.neighbors(direction, choice)] = 1
            self._ban_unsupported(wave, counters, yy, xx, queue)
        self._propagate(wave, support, queue)
