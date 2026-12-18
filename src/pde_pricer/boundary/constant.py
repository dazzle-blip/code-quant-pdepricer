from pde_pricer.boundary.base import Dirichlet


class Constant(Dirichlet):
    """Boundary has fixed value."""

    def __init__(self, value):
        super().__init__()
        self._value = value

    def value(self, time, spots, discount_curve):
        return self._value
