import numpy as np
from pde_pricer.engine.slices import Slices
from pde_pricer.operator.base import Operator


class ConvectionDiffusionOperator(Operator):
    """Convection Diffusion operator L in dV/dtau = L V, where tau is time to expiry.
    
    L V = 1/2 s^2 V_xx + b V_x - c V per axis, and the cross terms rho_ij s_i s_j V_ij.
    """

    def __init__(self, models, correlation, discount_curve):
        super().__init__(models)
        self._correlation = correlation # rho between axes i and j
        self._discount_curve = discount_curve

    def diagonals(self, timeslice, axis_index, period):
        """Return the lower, main and upper diagonal of L along an axis.
        """
        model = self._models[axis_index]

        mesh = timeslice.interior_mesh
        spot, dependent_spots = self._spots(axis_index, mesh)
        diffusion = 0.5 * model.volatility(period, spot, dependent_spots)**2
        drift = model.drift(period, spot, dependent_spots)
        # Note: currently -rV is shared between axes
        discount = self._discount_curve.rate(*period) / len(self._models) 

        d1_lower, d1_diag, d1_upper = timeslice.along(timeslice.d1_weights(axis_index), axis_index)
        d2_lower, d2_diag, d2_upper = timeslice.along(timeslice.d2_weights(axis_index), axis_index)
        lower = diffusion * d2_lower + drift * d1_lower
        diag = diffusion * d2_diag + drift * d1_diag - discount
        upper = diffusion * d2_upper + drift * d1_upper

        shape = tuple(n - 2 for n in timeslice.values.shape)
        return tuple(np.broadcast_to(x, shape) for x in (lower, diag, upper))

    def explicit_axis(self, known_timeslice, axis_index, period):
        """Return the part of L V acting along one axis, at the interior nodes.

        Along the axis, each node is a*V[i-1] + b*V[i] + c*V[i+1].
        """
        
        # Move axis of interest to the front, to give consistent slicing.
        lower, diag, upper = (np.moveaxis(x, axis_index, 0) for x in self.diagonals(known_timeslice, axis_index, period))
        
        # Move axis of interest to the front. This is full slice as we are differencing using the edge nodes,
        # while we keep the interior nodes for the other dimensions to align with interior of the face we are writing.
        ndim = known_timeslice.values.ndim
        remaining_interior = known_timeslice.interior[1:]   # interior of the axes other than this one
        values = np.moveaxis(known_timeslice.values, axis_index, 0)[(Slices.ALL,) + remaining_interior] 

        # These lookups of value are sliced only by the first dimension, the others have already been sliced.
        axis_results = lower * values[Slices.BELOW] + diag * values[Slices.INNER] + upper * values[Slices.ABOVE]

        result = np.zeros_like(known_timeslice.values)
        # Set these interior results and restore index order.
        result[known_timeslice.interior] = np.moveaxis(axis_results, 0, axis_index)
        return result

    def explicit_mixed(self, known_timeslice, period):
        """Return the cross terms for each timeslice interior node.
        
        rho_ij * s_i * s_j * d2V/(dx_i dx_j)

        """
        values = known_timeslice.values
        ndim = values.ndim
        mesh = known_timeslice.mesh

        def sigma(axis_index):
            return self._models[axis_index].volatility(period, *self._spots(axis_index, mesh))

        def mixed_derivative(array, i, j):
            derivative = array
            for axis_index in (i, j):
                lower, diag, upper = known_timeslice.d1_weights(axis_index)
                # We move to final index because numpy broadcasting weights from the right.
                lines = np.moveaxis(derivative, axis_index, -1)
                out = np.zeros_like(lines)
                out[..., Slices.INNER] = lower*lines[..., Slices.BELOW] + diag*lines[..., Slices.INNER] + upper*lines[..., Slices.ABOVE]
                derivative = np.moveaxis(out, -1, axis_index)
            return derivative

        result = np.zeros_like(values)
        # Loop over each ordered pair once, so double the result for each unordered pair.
        for i in range(ndim):
            for j in range(i + 1, ndim):
                rho = self._correlation[i, j]
                if rho == 0:
                    continue
                result += rho * sigma(i) * sigma(j) * mixed_derivative(values, i, j)
        return result

    def explicit(self, known_timeslice, period):
        """Return L V for the interior timeslice using every axis plus the cross terms."""
        result = self.explicit_mixed(known_timeslice, period)
        for axis_index in range(len(self._models)):
            result += self.explicit_axis(known_timeslice, axis_index, period)
        return result
