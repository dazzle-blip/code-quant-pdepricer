from pde_pricer.engine.slices import Slices


class TimeSlice:
    """The grid at one time index."""

    def __init__(self, grid, time, values):
        self._grid = grid
        self.time = time
        self._values = values
        self.interior = (Slices.INNER,) * values.ndim
        self.mesh = grid.mesh
        self.interior_mesh = grid.interior_mesh
    @property
    def values(self):
        """The values at this time, a view into the grid."""
        return self._values

    @values.setter
    def values(self, new):
        self._values[...] = new

    def along(self, weights, axis_index):
        """Return 1D weights shaped to broadcast along an axis of the values."""
        shape = [1] * self.values.ndim
        shape[axis_index] = -1
        return tuple(w.reshape(shape) for w in weights)

    def d1_weights(self, axis_index):
        """First derivative weights along an axis."""
        return self._grid.d1_weights(axis_index)

    def d2_weights(self, axis_index):
        """Second derivative weights along an axis."""
        return self._grid.d2_weights(axis_index)