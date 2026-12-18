import numpy as np


class TermStructure:
    """Discount factors by time, in years from today."""

    def discount(self, t):
        """Discount factor P(0, t) from today to t."""
        raise NotImplementedError

    def discount_between(self, t, T):
        """Discount factor P(t, T) from t to T, as P(0, T) / P(0, t)."""
        return self.discount(T) / self.discount(t)

    def forward(self, spot, t, T):
        """Forward F(t, T) for delivery at T with the stock at spot at t, as spot / P(t, T)."""
        return spot / self.discount_between(t, T)

    def rate(self, t1, t2):
        """Average continuously compounded rate from t1 to t2 (t2 > t1).

        r = -ln(P(0, t2) / P(0, t1)) / (t2 - t1)
        """
        return -np.log(self.discount_between(t1, t2)) / (t2 - t1)
