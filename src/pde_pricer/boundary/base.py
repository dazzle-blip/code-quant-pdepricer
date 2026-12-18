class Dirichlet:
    """Fixed option value on one boundary of the grid."""

    def __init__(self, *underlyings):
        self.underlyings = underlyings   # the underlyings the value depends on

    def value(self, time, spots, discount_curve):
        """Option value on the boundary, returns scalar or array that broadcasts against the edge.

        spots is a dict {underlying: spot}. Single value for the boundary's own axis, node arrays for the others.
        e.g. axes (S1, S2) on an S1 boundary, time is (nt, 1), S2 is (n2,) and value is (nt, n2).
        """
        raise NotImplementedError
