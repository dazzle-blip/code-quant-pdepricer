import numpy as np
from pde_pricer.event.base import Event


class Exchange(Event):
    """max(S_long - S_short, 0) at `time`."""

    def __init__(self, long, short, time, state=0):
        super().__init__(time, state=state)
        self._long, self._short = long, short

    def resolve(self, time, spots, values):
        S_long = spots[self._long]
        S_short = spots[self._short]
        return np.maximum(S_long - S_short, 0.0)
