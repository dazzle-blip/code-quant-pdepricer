import numpy as np
from pde_pricer.boundary.forward import Forward


class ForwardCall(Forward):
    """Worth a call on the forward on the face: max(P_d(t, T) * (F(t, T) - K), 0), i.e. the call's
    value when the underlying has no randomness left.

    This is used for volatility dimension, where vol -> 0. But its instricnctly linked to the payoff itself,
    so I view this as a temporary measure.
    
    This can be handled instead
      a) as part of the PDE to solve, but requires one-way (into the grid) solving as opposed to central.
      b) achieving a) through a reduced PDE at boundary.
    """

    def value(self, time, spots, discount_curve):
        """max(P_d(t, T) * (F(t, T) - K), 0)"""
        return np.maximum(super().value(time, spots, discount_curve), 0.0)
