import numpy as np


class PDESolution:
    """Reads the results of a solved PDESolver."""

    def __init__(self, solver, interpolator):
        if not solver.solved:
            raise ValueError("Call solve() before reading a solution.")
        self._grid = solver.grid(0)                # state 0 is the trade as it stands today
        self._underlyings = solver.underlyings
        self._interpolator = interpolator

    def price(self):
        """Today's value at every underlying's spot."""
        values = self._grid.time_slice(0).values

        # Interpolate one axis at a time. Each pass removes the first remaining axis.
        for underlying, mesh in zip(self._underlyings, self._grid.mesh):
            nodes = mesh.ravel()
            values = np.apply_along_axis(
                lambda line: self._interpolator.interpolate(underlying.spot, nodes, line), 0, values)
        return float(values)

    def surface(self):
        """The value at every time and node, for plotting"""
        times = np.array(self._grid.times)
        nodes = {u: s.ravel() for u, s in zip(self._underlyings, self._grid.mesh)}
        values = np.array([self._grid.time_slice(k).values for k in range(len(times))])   # a copy
        return times, nodes, values
