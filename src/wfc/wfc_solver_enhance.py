"""WFC using sparse row unions for AC-3 propagation."""

import numpy as np

from .wfc_solver import WFCSolver


class WFCSolverEnhanced(WFCSolver):
    def _supported(self, possible, direction):
        if len(possible) == 1:
            supported = np.zeros(self.lib.K, dtype=bool)
            supported[self.compatibility.neighbors(direction, possible[0])] = True
            return supported
        matrix = self.compatibility.matrices[direction]
        return np.asarray(matrix[possible].getnnz(axis=0)) > 0
