import numpy as np
from pde_pricer.event.base import Event


class KnockIn(Event):
    """Up and In with spot >= barrier, the value becomes that of the knocked in state.

    """

    def __init__(self, underlying, barrier, start, end, state, in_state):
        super().__init__(start, end, state, dependent_states=(in_state,))
        self._underlying = underlying
        self._in_state = in_state
        self._barrier = barrier          # physical

    def resolve(self, time, spots, values):
        return np.where(spots[self._underlying] >= self._barrier,
                        values[self._in_state], values[self.state])
