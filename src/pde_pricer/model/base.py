class Model:
    """PDE Dynamics of a single underlying

    period is (t1, t2), the time step being solved.
    """

    def __init__(self, underlying, *dependent_underlyings):
        self.underlying = underlying                        # driving underlying
        self.dependent_underlyings = dependent_underlyings    # dependent underlying

    def drift(self, period, spot, dependent_spots):
        """b: coefficient of dV/dx. Shaped for grid broadcast."""
        raise NotImplementedError

    def volatility(self, period, spot, dependent_spots):
        """s: diffusion is 1/2 s^2 on d2V/dx2. Shaped for grid broadcast."""
        raise NotImplementedError
