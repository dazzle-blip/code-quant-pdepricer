import numpy as np
from pde_pricer.model.base import Model


class CIR(Model):
    """CIR model drives its underlying X:

        dX = kappa (theta - X) dt + xi sqrt(X) dW
    """

    def __init__(self, underlying, kappa, theta, xi):
        super().__init__(underlying)
        self._underlying = underlying
        self._kappa = kappa
        self._theta = theta
        self._xi = xi

    @property
    def feller_holds(self):
        """Whether X stays above 0 (2 kappa theta >= xi^2). 
        If not, the X = 0 edge affects the price."""
        return 2 * self._kappa * self._theta >= self._xi ** 2

    def drift(self, period, spot, dependent_spots):
        return self._kappa * (self._theta - spot)

    def volatility(self, period, spot, dependent_spots):
        return self._xi * np.sqrt(spot)
