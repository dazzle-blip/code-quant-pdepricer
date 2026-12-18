from pde_pricer.model.base import Model


class BlackScholes(Model):
    """Black Scholes model follows GBM with drift r S and constant volatility sigma S.
    """

    def __init__(self, underlying, forward_curve, sigma=0.2):
        super().__init__(underlying)
        self._forward_curve = forward_curve
        self._sigma = sigma

    def drift(self, period, spot, dependent_spots):
        # b = r x
        return self._forward_curve.rate(*period) * spot

    def volatility(self, period, spot, dependent_spots):
        # s = sigma x, so diffusion 1/2 s^2 = 1/2 sigma^2 x^2
        return self._sigma * spot
