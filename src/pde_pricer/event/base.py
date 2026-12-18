class Event:
    rough = True   # can leave a kink or jump across spot

    def __init__(self, time_start, time_end=None, state=0, dependent_states=None):
        self._time_start = time_start
        self._time_end = time_start if time_end is None else time_end   # a single time is a zero-width window
        self.state = state                      # the grid this event is filed under and writes to
        self.dependent_states = tuple(dependent_states or ())   # other states it reads
        self.transition = bool(self.dependent_states)          # True if it reads states other than its own

    def times(self):
        """Return the start and end time. End equals start for an event at a single time.
        """
        return self._time_start, self._time_end

    def all_states(self):
        """Return the event's own state followed by its dependent_states."""
        return (self.state, *self.dependent_states)

    def resolve(self, time, spots, values):
        """Return the new values at every node of the timeslice, as an array."""
        raise NotImplementedError
