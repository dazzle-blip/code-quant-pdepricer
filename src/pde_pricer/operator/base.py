class Operator:
    """Spatial linear operator L in dV/dtau = L V, tau being time to expiry.

    Built from a model per axis and the grid's difference weights.
    Results only cover the interior nodes, and the explicit ones are shaped like the timeslice.
    period is (t1, t2), the time step being solved.
    """

    def __init__(self, models):
        self._models = list(models)
        self._axis_index_of = {m.underlying: axis_index for axis_index, m in enumerate(self._models)}

    def _spots(self, axis_index, mesh):
        """Returns spots of the axis's own underlying, and {underlying: spots} for its dependent underlyings."""
        model = self._models[axis_index]
        dependent_spots = {u: mesh[self._axis_index_of[u]] for u in model.dependent_underlyings}
        return mesh[axis_index], dependent_spots

    def diagonals(self, timeslice, axis_index, period):
        """Returns lower, main and upper diagonal of L along an axis.

        Coefficients of V[i-1], V[i] and V[i+1], shaped like the interior block.
        """
        raise NotImplementedError

    def explicit_axis(self, known_timeslice, axis_index, period):
        """Returns dV/dtau from one axis."""
        raise NotImplementedError

    def explicit_mixed(self, known_timeslice, period):
        """Returns the cross derivative part of dV/dtau."""
        raise NotImplementedError

    def explicit(self, known_timeslice, period):
        """Returns the full dV/dtau = L V."""
        raise NotImplementedError
