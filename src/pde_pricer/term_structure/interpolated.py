import numpy as np
from pde_pricer.term_structure.base import TermStructure


class InterpolatedTermStructure(TermStructure):
    """Discount factors given at pillar dates, interpolating log P between them."""

    def __init__(self, pillars, discount_factors, interpolator):
        # Today is added as a pillar: P(0, 0) = 1, so log P = 0.
        self._pillars = np.concatenate(([0.0], pillars))
        self._logs = np.concatenate(([0.0], np.log(discount_factors)))
        self._interpolator = interpolator

    def discount(self, t):
        """P(0, t)"""
        if np.any(t > self._pillars[-1] + 1e-10):
            raise ValueError("t is beyond the last pillar of the term structure.")
        return np.exp(self._interpolator.interpolate(t, self._pillars, self._logs))
