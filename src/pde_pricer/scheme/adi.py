import numpy as np
from pde_pricer.scheme.base import Scheme
from pde_pricer.scheme.theta import ThetaScheme


class ADIScheme(Scheme):
    """Basic (Douglas) ADI.
    
        Applies an explicit predictor for the whole operator, 
        then applies implicit sweep per axis.

        Y0 = V + dt F(V) 
        For each axis i, solving for Y_i
        (I - theta dt L_i) Y_i = Y_(i-1) - theta dt L_i V
        Final Y_last
    """

    def __init__(self, theta=0.5):
        self._theta = theta

    def supports(self, ndim):
        return ndim >= 1

    def rannacher_scheme(self):
        """The implicit version, for Rannacher steps. Douglas, with no correction."""
        return ADIScheme(theta=1.0)

    def step(self, known, target, operator):
        dt = known.time - target.time
        self.explicit(known, target, operator, dt)
        explicit_results = target.values.copy()   # the explicit step's values, the sweeps overwrite them
        self.implicit(known, target, operator, dt)
        self.correct(known, target, operator, dt, explicit_results)

    def explicit(self, known, target, operator, dt):
        """Explicit prediction V + dt F(V), written straight into the target interior (edges hold the boundary values)."""
        interior = known.interior
        period = (target.time, known.time)   # (t1, t2) of the step being solved
        target.values[interior] = (known.values + dt * operator.explicit(known, period))[interior]

    def implicit(self, known, target, operator, dt):
        """The implicit sweep along each axis in turn, in place on target.values, which holds the explicit prediction on entry.
        Edge nodes on any axis are not solved for: they stay at the boundary values."""
        theta = self._theta

        # No op if fully explict.
        if theta == 0:
            return

        period = (target.time, known.time)
        values = target.values
        ndim = values.ndim
        interior = target.interior
        remaining_interior = interior[1:]   # interior of the axes other than the swept one

        for axis_index in range(ndim):
            # Right-hand side Y_(i-1) - theta dt L_i V at the interior nodes, taken before this sweep overwrites it
            d = (values - theta * dt * operator.explicit_axis(known, axis_index, period))[interior]

            # Matrix I - theta dt L_i, as three diagonals over the interior block
            a, b, c = operator.diagonals(target, axis_index, period)
            a, b, c = -theta * dt * a, 1 - theta * dt * b, -theta * dt * c

            # Boundary values at the two ends of this axis, at every position of the other axes
            along = np.moveaxis(values, axis_index, 0)   # view: the two ends are along[0] and along[-1]
            low, high = along[0][remaining_interior], along[-1][remaining_interior]

            values[interior] = ThetaScheme.solve_implicit(d, a, b, c, low, high, axis_index)

    def correct(self, known, target, operator, dt, explicit_results):
        """Corrector, run after the implicit sweeps. Noop for Douglas.

        explicit_results: a copy of the values after the explicit step, before the sweeps overwrote them."""
        pass
