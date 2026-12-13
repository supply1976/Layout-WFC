"""WFC and greedy solvers for application-independent token adjacency tables.

All solvers consume a CompatibilityTable and optional token frequencies.
They do not inspect patches, input sources, rule names, or output encodings.
"""

from abc import ABC, abstractmethod
from collections import deque

import numpy as np

from .compatibility import DIRECTIONS, OPPOSITE, UP, RIGHT, DOWN, LEFT
from .validation import positive_int, validate_frequencies

DEFAULT_SOLVER = "wfc_enhanced"


class ContradictionError(RuntimeError):
    """No valid completion remains for this attempt."""


class InitialContradictionError(ContradictionError):
    """Constraints fail before random choices; retrying seeds cannot help."""


class BaseSolver(ABC):
    """Shared request validation, sampling weights, and result validation."""

    def __init__(self, compatibility, frequencies=None):
        self.compatibility = compatibility
        self.K = compatibility.K
        self.frequencies = validate_frequencies(frequencies, self.K)
        self.weights = self.frequencies / self.frequencies.max()
        self.weight_logs = np.zeros_like(self.weights)
        np.log(self.weights, out=self.weight_logs, where=self.weights > 0)
        self.weight_logs *= self.weights

    def _validate_request(self, H, W, seed, start_token):
        H, W = positive_int(H, "H"), positive_int(W, "W")
        if seed is not None and (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or not 0 <= seed <= np.iinfo(np.int64).max
        ):
            raise ValueError("seed must be an integer between 0 and 2**63-1 or None")
        if start_token is not None and (
            isinstance(start_token, (bool, np.bool_))
            or not isinstance(start_token, (int, np.integer))
            or not 0 <= start_token < self.K
        ):
            raise ValueError(f"start_token must be in [0, {self.K})")
        return H, W, np.random.default_rng(seed)

    def _choose(self, allowed, rng):
        local = self.frequencies[allowed]
        local = local / local.max()
        return int(rng.choice(allowed, p=local / local.sum()))

    def _observe(self, wave, rng):
        options = wave.sum(axis=2)
        if np.any(options == 0):
            raise ContradictionError("empty domain during observation")
        unresolved = options > 1
        if not unresolved.any():
            return None
        totals = (wave * self.weights).sum(axis=2)
        weighted_logs = (wave * self.weight_logs).sum(axis=2)
        entropy = np.zeros_like(totals)
        np.log(totals, out=entropy, where=totals > 0)
        entropy -= np.divide(
            weighted_logs, totals, out=np.zeros_like(totals), where=totals > 0
        )
        entropy[~unresolved] = np.inf
        entropy += rng.random(entropy.shape) * 1e-6
        y, x = np.unravel_index(np.argmin(entropy), entropy.shape)
        return int(y), int(x), self._choose(np.flatnonzero(wave[y, x]), rng)

    def _finish(self, grid):
        # A violation here is an implementation error, not a retryable failure.
        self.compatibility.validate_grid(grid)
        return grid

    @abstractmethod
    def solve(self, H, W, seed=None, start_token=None):
        """Return a fully compatible (H, W) integer grid or raise ContradictionError."""


class WaveSolver(BaseSolver):
    """Shared WFC loop: initialize, pin, observe by entropy, and propagate."""

    def solve(self, H, W, seed=None, start_token=None):
        H, W, rng = self._validate_request(H, W, seed, start_token)
        wave = np.ones((H, W, self.K), dtype=bool)
        try:
            state = self._initialize(wave)
            if start_token is not None:
                self._collapse(wave, state, 0, 0, start_token)
        except ContradictionError as exc:
            raise InitialContradictionError(
                f"constraints are inconsistent before random choices for {H}x{W} tokens"
                f" (start_token={start_token}); changing the seed cannot help: {exc}"
            ) from exc
        while (observation := self._observe(wave, rng)) is not None:
            self._collapse(wave, state, *observation)
        return self._finish(np.argmax(wave, axis=2))

    @abstractmethod
    def _initialize(self, wave):
        """Establish initial arc consistency and return propagation state."""

    @abstractmethod
    def _collapse(self, wave, state, y, x, choice):
        """Pin one domain and propagate its consequences."""


class WFCSolver(WaveSolver):
    """Reference WFC with explicit neighbor unions and AC-3 propagation."""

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
        supported = np.zeros(self.K, dtype=bool)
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


class WFCSolverEnhanced(WFCSolver):
    """Default WFC: use sparse row unions to accelerate AC-3 propagation."""

    def _supported(self, possible, direction):
        if len(possible) == 1:
            supported = np.zeros(self.K, dtype=bool)
            supported[self.compatibility.neighbors(direction, possible[0])] = True
            return supported
        matrix = self.compatibility.matrices[direction]
        return np.asarray(matrix[possible].getnnz(axis=0)) > 0


class WFCSolverEnhanced2(WaveSolver):
    """AC-4 WFC with incremental bans and 32-bit support counters."""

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


class MRFSolver(BaseSolver):
    """Greedy row-major sampling constrained by the upper and left neighbors."""

    def solve(self, H, W, seed=None, start_token=None):
        H, W, rng = self._validate_request(H, W, seed, start_token)
        grid = np.full((H, W), -1, dtype=np.int64)
        grid[0, 0] = (
            self._choose(np.arange(self.K), rng)
            if start_token is None else start_token
        )
        for y in range(H):
            for x in range(W):
                if y == 0 and x == 0:
                    continue
                possible = np.ones(self.K, dtype=bool)
                neighbors = (
                    (DOWN, grid[y - 1, x] if y else None),
                    (RIGHT, grid[y, x - 1] if x else None),
                )
                for direction, token in neighbors:
                    if token is not None:
                        supported = np.zeros(self.K, dtype=bool)
                        supported[self.compatibility.neighbors(direction, token)] = True
                        possible &= supported
                allowed = np.flatnonzero(possible)
                if not allowed.size:
                    raise ContradictionError(f"greedy sampling reached a dead end at ({y}, {x})")
                # Retain uniform sampling after the frequency-weighted first cell.
                grid[y, x] = rng.choice(allowed)
        return self._finish(grid)


SOLVERS = {
    "wfc": WFCSolver,
    "wfc_enhanced": WFCSolverEnhanced,
    "wfc_enhanced2": WFCSolverEnhanced2,
    "mrf": MRFSolver,
}
