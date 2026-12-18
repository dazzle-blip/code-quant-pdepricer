import numpy as np
from pde_pricer.term_structure.base import TermStructure


class FlatTermStructure(TermStructure):
    """The same rate at every time."""

    def __init__(self, r):
        self._r = r

    def discount(self, t):
        """P(0, t) = exp(-r * t)"""
        return np.exp(-self._r * t)
