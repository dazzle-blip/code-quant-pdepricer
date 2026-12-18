from pde_pricer.boundary.base import Dirichlet


class Forward(Dirichlet):
    """Boundary has value of forward of maturity."""

    def __init__(self, underlying, strike, forward_curve, maturity):
        super().__init__(underlying)
        self._underlying = underlying
        self._strike = strike
        self._forward_curve = forward_curve
        self._maturity = maturity

    def value(self, time, spots, discount_curve):
        """P_d(t, T) * (F(t, T) - K)"""
        forward = self._forward_curve.forward(spots[self._underlying], time, self._maturity)
        return discount_curve.discount_between(time, self._maturity) * (forward - self._strike)
