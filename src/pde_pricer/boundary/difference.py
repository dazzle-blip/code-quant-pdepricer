from pde_pricer.boundary.base import Dirichlet


class Difference(Dirichlet):
    """Boundary worth the difference of the forwards of two underlyings."""

    def __init__(self, a, b, forward_curve_a, forward_curve_b, maturity):
        super().__init__(a, b)
        self._a, self._b = a, b
        self._forward_curve_a = forward_curve_a
        self._forward_curve_b = forward_curve_b
        self._maturity = maturity

    def value(self, time, spots, discount_curve):
        """P_d(t, T) * (F_a(t, T) - F_b(t, T))"""
        forward_a = self._forward_curve_a.forward(spots[self._a], time, self._maturity)
        forward_b = self._forward_curve_b.forward(spots[self._b], time, self._maturity)
        return discount_curve.discount_between(time, self._maturity) * (forward_a - forward_b)
