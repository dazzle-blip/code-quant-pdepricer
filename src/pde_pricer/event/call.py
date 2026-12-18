import numpy as np
from pde_pricer.event.base import Event


class Call(Event):

    def __init__(self, underlying, strike, time, state=0):
        super().__init__(time, state=state)
        self._underlying = underlying
        self._strike = strike          # physical

    def resolve(self, time, spots, values):
        S = spots[self._underlying]
        return np.maximum(S - self._strike, 0.0)
