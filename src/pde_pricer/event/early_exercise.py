import numpy as np
from pde_pricer.event.base import Event


class EarlyExercise(Event):
    """Exercises if the payoff attached is greater than continuation value.

    Applies at every time step from time_start to time_end, or at one time if time_end is omitted.
    """

    def __init__(self, payoff, time_start, time_end=None):
        super().__init__(time_start, time_end, state=payoff.state)
        self._payoff = payoff

    def resolve(self, time, spots, values):
        return np.maximum(values[self.state], self._payoff.resolve(time, spots, values))
