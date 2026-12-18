from pde_pricer.model.base import Model


class StochasticVolEquity(Model):
    """Stochastic volatility model drives its underlying S, with volatility read from another underlying X:

        dS = r S dt + vol(X) S dW

    vol maps X to a volatility, e.g. np.sqrt if X is a variance.
    """

    def __init__(self, underlying, vol_underlying, vol, forward_curve):
        super().__init__(underlying, vol_underlying)
        self._vol_underlying = vol_underlying
        self._vol = vol
        self._forward_curve = forward_curve

    def drift(self, period, spot, dependent_spots):
        return self._forward_curve.rate(*period) * spot

    def volatility(self, period, spot, dependent_spots):
        v = dependent_spots[self._vol_underlying]
        return self._vol(v) * spot
