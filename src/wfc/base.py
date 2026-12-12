"""Shared solver contracts, validation, and weighted observation."""

from abc import ABC, abstractmethod

import numpy as np

from .patterns import positive_int


class ContradictionError(RuntimeError):
    """No valid completion remains for this attempt; another seed may succeed."""


class BaseSolver(ABC):
    def __init__(self, library, compatibility):
        compatibility.validate_library(library)
        self.lib = library
        self.compatibility = compatibility
        self.weights = library.frequencies / library.frequencies.max()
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
            or not 0 <= start_token < self.lib.K
        ):
            raise ValueError(f"start_token must be in [0, {self.lib.K})")
        return H, W, np.random.default_rng(seed)

    def _choose(self, allowed, rng):
        local = self.lib.frequencies[allowed]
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
    def solve(self, H, W, seed=None, start_token=None):
        H, W, rng = self._validate_request(H, W, seed, start_token)
        wave = np.ones((H, W, self.lib.K), dtype=bool)
        state = self._initialize(wave)
        if start_token is not None:
            self._collapse(wave, state, 0, 0, start_token)
        while (observation := self._observe(wave, rng)) is not None:
            self._collapse(wave, state, *observation)
        return self._finish(np.argmax(wave, axis=2))

    @abstractmethod
    def _initialize(self, wave):
        """Establish initial arc consistency and return propagation state."""

    @abstractmethod
    def _collapse(self, wave, state, y, x, choice):
        """Pin one domain and propagate its consequences."""
