import numpy as np
from pde_pricer.engine.grid import Grid, SpaceGridSpec
from pde_pricer.operator.convection_diffusion import ConvectionDiffusionOperator


class PDESolver:
    def __init__(self, scheme, axes, events, discount_curve, correlations=None, rannacher=0, timestep=0.01):
        """Takes the axes, events, scheme and discount curve, builds the grids and solves them.

        rannacher: after a rough event, split each of the next two steps into this many implicit steps. 0 is off.
        timestep: the largest time step, in years.
        Read the results with PDESolution."""
        self._scheme = scheme
        self._rannacher = rannacher
        self._rannacher_scheme = scheme.rannacher_scheme() if rannacher else None
        self._timestep = timestep   # years

        self._events = events
        self._discount_curve = discount_curve
        self._correlations = correlations
        self._axes = tuple(axes)
        self._underlyings = tuple(a.underlying for a in self._axes)
        self.solved = False
        self.build()

    @property
    def underlyings(self):
        """The underlying of each axis, in axis order."""
        return self._underlyings

    def grid(self, state=0):
        """The grid of a state."""
        return self._grids[state]

    def build(self):
        self.build_operator()
        self.build_from_events()
        self.build_grids()
        self.build_boundaries()

    def build_operator(self):
        """Build the operator from the axes' models and the correlation matrix of their underlyings.
        """
        rho = np.eye(len(self._axes))
        for (a, b), corr in (self._correlations or {}).items():
            i, j = self._underlyings.index(a), self._underlyings.index(b)
            rho[i, j] = rho[j, i] = corr
        if np.linalg.eigvalsh(rho).min() < -1e-10: # Above zero taking into account numerical resolution.
            raise ValueError("Rhos not PSD.")

        # Temporary Hardcoded global operator.
        self._operator = ConvectionDiffusionOperator([a.model for a in self._axes], rho, self._discount_curve)

    def build_from_events(self):
        self._states = set()
        self._event_times = []   # raw times of the events
        rough_times = set()

        # Ensure key events on grid.
        for event in self._events:
            self._states.update(event.all_states())
            self._event_times.extend(round(float(t), 10) for t in event.times())
            if event.rough:
                rough_times.update(round(float(t), 10) for t in event.times())

        # Grid Interpolation: the time grid built from the event times.
        self._times = sorted({round(float(t), 10) for t in np.arange(0, max(self._event_times), self._timestep)} | set(self._event_times))

        self._rannacher_times = set()
        if self._rannacher_scheme:
            self._add_rannacher_steps(rough_times)

        # Index events by (time index, state) for lookup during solve.
        # An event is filed under the state it reads from.
        self._internal_events_at = {}     # events that read only their own state
        self._transition_events_at = {}   # events that read other states
        for event in self._events:
            events_at = self._transition_events_at if event.transition else self._internal_events_at
            start, end = (round(float(t), 10) for t in event.times())
            for k, time in enumerate(self._times):
                if start <= time <= end:
                    events_at.setdefault((k, event.state), []).append(event)

    def _add_rannacher_steps(self, rough_times):
        """Rannacher: split the two time steps going backwards from each rough event time."""
        new_times = set()
        for time in rough_times:
            k = self._times.index(time)
            for j in range(max(k - 2, 0), k):   # the two steps below it
                # this step cut into equal parts, both ends included
                parts = np.linspace(self._times[j], self._times[j + 1], self._rannacher + 1)
                parts = [round(float(t), 10) for t in parts]
                new_times.update(parts)
                self._rannacher_times.update(parts[:-1]) 
        self._times = sorted(set(self._times) | new_times)

    def build_grids(self):
        n_grids = len(self._states)
        specs = [a.grid_spec or SpaceGridSpec.default(a.underlying) for a in self._axes]

        # One grid per discrete state, all on the same axes.
        self._grids = [Grid(self._times, specs) for _ in range(n_grids)]

    def build_boundaries(self):
        """Write the Dirichlet boundary values into every time slice of every grid."""
        for axis_index, a in enumerate(self._axes):
            lower = self._calculate_boundary(a.lower_boundary, axis_index, 0)
            upper = self._calculate_boundary(a.upper_boundary, axis_index, -1)
            for grid in self._grids:
                grid.set_edge(axis_index, 0, lower)
                grid.set_edge(axis_index, -1, upper)

    def _calculate_boundary(self, dirichlet, axis_index, edge):
        """Return the Dirichlet values at one end of an axis, shaped (time, other axes)."""
        grid = self._grids[0]   # all grids share the layout
        spots = grid.get_edge_mesh(axis_index, edge)
        prices = {u: spots[self._underlyings.index(u)] for u in dirichlet.underlyings}
        return dirichlet.value(grid.time_mesh, prices, self._discount_curve)

    def solve(self):
        """Solve the PDE backwards from maturity to today.

        At each time index the internal events go first, followed by ones with state transition."""
        last = len(self._times) - 1
        self._resolve_events(self._internal_events_at, last)
        self._resolve_events(self._transition_events_at, last)
        for k in range(last - 1, -1, -1):
            scheme = self._rannacher_scheme if self._times[k] in self._rannacher_times else self._scheme
            for grid in self._grids:   # step every grid first
                scheme.step(grid.time_slice(k + 1), grid.time_slice(k), self._operator)
            self._resolve_events(self._internal_events_at, k)
            self._resolve_events(self._transition_events_at, k)
        self.solved = True

    def _resolve_events(self, events_at, k):
        """Apply the events filed at a time index, on every node."""

        for state, grid in enumerate(self._grids):
            for event in events_at.get((k, state), []):
                timeslice = grid.time_slice(k)
                spots = dict(zip(self._underlyings, timeslice.mesh))
                values = {s: self._grids[s].time_slice(k).values for s in event.all_states()}
                timeslice.values = event.resolve(self._times[k], spots, values)

