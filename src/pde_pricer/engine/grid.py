import numpy as np
from pde_pricer.engine.slices import Slices
from pde_pricer.engine.time_slice import TimeSlice


class SpaceGridSpec:
    def __init__(self, lo, hi, n):
        self._lo, self._hi, self._n = lo, hi, n

    def nodes(self):
        return np.linspace(self._lo, self._hi, self._n)

    @staticmethod
    def default(underlying):
        return SpaceGridSpec(0, 5 * underlying.spot, 100)

class SinhGridSpec(SpaceGridSpec):
    """Nodes clustered on a single centre, spreading smoothly away from it."""

    def __init__(self, lo, hi, n, centre, width):
        super().__init__(lo, hi, n)
        self._centre = centre
        self._width = width

    def nodes(self):

        # The ends in u from x.
        # With x = lo and x = hi, inverted to u = arcsinh((x - centre) / width)
        u_lo = np.arcsinh((self._lo - self._centre) / self._width)
        u_hi = np.arcsinh((self._hi - self._centre) / self._width)

        # Uniform distribution for u
        u = np.linspace(u_lo, u_hi, self._n)

        # Transform to sinh.
        # x = centre + width * sinh(u)
        x = self._centre + self._width * np.sinh(u)
        x[0] = self._lo     # remove rounding error at the ends
        x[-1] = self._hi
        return x


class Grid:

    def __init__(self, times, specs):

        # Plain nouns are 1D arrays. Mesh suffix means shaped to broadcast against the values.

        # Generate each axis's node coordinates from its spec (1D)
        self._specs = specs # Grid building specifications.
        self._nodes = [s.nodes() for s in specs]
        # Broadcasting version

        self.mesh = np.ix_(*self._nodes)
        # The same without the edge nodes. For a 2D grid of 5 by 4 nodes, mesh has shapes (5, 1) and (1, 4),
        # and interior_mesh has shapes (3, 1) and (1, 2).
        self.interior_mesh = np.ix_(*(n[Slices.INNER] for n in self._nodes))
        
        # Set time dimension for the grid.
        self._times = times # Grid times
        # Broadcasting version
        self.time_mesh = np.reshape(times, (-1,) + (1,) * (len(specs) - 1))

        
        # Generate grid size from dimensions specified by time and space nodes.
        self._grid = np.zeros((len(times), *map(len, self._nodes)))

    @property
    def times(self):
        """The times of the grid, in years from today."""
        return self._times

    def time_slice(self, k):
        """The spatial slice of the grid at fixed time."""
        return TimeSlice(self, self._times[k], self._grid[k])   # view into the grid; writes go through

    def get_edge_mesh(self, axis_index, edge):
        """Return each axis's nodes shaped to broadcast over an edge, which has time first."""

        # For each other axis, get its mesh and drop the broadcasting axis.
        mesh = [np.squeeze(s, axis=axis_index) for i, s in enumerate(self.mesh) if i != axis_index]
        # insert the node coordinate at the axis's boundary.
        mesh.insert(axis_index, self.mesh[axis_index].ravel()[edge])
        return tuple(mesh)

    def set_edge(self, axis_index, edge, values):
        """Set the grid's values at one end of an axis, for every time. values are shaped (time, other axes).

        edge is 0 for the lower end and -1 for the upper end."""
        np.moveaxis(self._grid, axis_index + 1, 0)[edge] = values   # time is array axis 0

    def d1_weights(self, axis_index):
        """Generates the weights for the interior grid nodes such that:
        dV/dx ~ lower*V[i-1] + diag*V[i] + upper*V[i+1].
        Returns lower, diag and upper tuple"""

        nodes = self._nodes[axis_index]
        left = nodes[Slices.INNER] - nodes[Slices.BELOW]
        right = nodes[Slices.ABOVE] - nodes[Slices.INNER]
        span = left + right


        # The gradient_* variables below are only the coefficients on grid values (prices)

        # gradient_left = (V[i] - V[i-1]) / left
        #               = gradient_left_lower*V[i-1] + gradient_left_diag*V[i] + gradient_left_upper*V[i+1]

        gradient_left_lower = -1 / left
        gradient_left_diag = 1 / left
        gradient_left_upper = 0

        # gradient_right = (V[i+1] - V[i]) / right
        #                = gradient_right_lower*V[i-1] + gradient_right_diag*V[i] + gradient_right_upper*V[i+1]
        gradient_right_lower = 0
        gradient_right_diag = -1 / right
        gradient_right_upper = 1 / right

        # Three-point central difference for non-uniform grids:
        # dV/dx = (right * gradient_left + left * gradient_right) / span
        # Second-order accurate for non-uniform grids.

        lower_w = (right * gradient_left_lower + left * gradient_right_lower) / span
        diag_w = (right * gradient_left_diag + left * gradient_right_diag) / span
        upper_w = (right * gradient_left_upper + left * gradient_right_upper) / span

        # For reference, a normal central difference is (V[i+1] - V[i-1]) / span
        # and only first-order accurate on non-uniform grids
        # lower_w = -1 / span
        # diag_w = 0
        # upper_w = 1 / span

        return lower_w, diag_w, upper_w

    def d2_weights(self, axis_index):
        """Generates the weights for the interior grid nodes such that:
        d2V/dx2 ~ lower*V[i-1] + diag*V[i] + upper*V[i+1].
        Returns lower, diag and upper tuple"""

        nodes = self._nodes[axis_index]
        left = nodes[Slices.INNER] - nodes[Slices.BELOW]
        right = nodes[Slices.ABOVE] - nodes[Slices.INNER]
        span = left + right

        # The gradient_* variables below are only the coefficients on grid values (prices)

        # gradient_left = (V[i] - V[i-1]) / left
        #               = gradient_left_lower*V[i-1] + gradient_left_diag*V[i] + gradient_left_upper*V[i+1]

        gradient_left_lower = -1 / left
        gradient_left_diag = 1 / left
        gradient_left_upper = 0

        # gradient_right = (V[i+1] - V[i]) / right
        #                = gradient_right_lower*V[i-1] + gradient_right_diag*V[i] + gradient_right_upper*V[i+1]
        gradient_right_lower = 0
        gradient_right_diag = -1 / right
        gradient_right_upper = 1 / right

        # Second derivative: the change in gradient across node i, over the mean of the two gaps:
        # d2V/dx2 = (gradient_right - gradient_left) / (span / 2)

        lower_w = (gradient_right_lower - gradient_left_lower) / (span / 2)
        diag_w = (gradient_right_diag - gradient_left_diag) / (span / 2)
        upper_w = (gradient_right_upper - gradient_left_upper) / (span / 2)

        return lower_w, diag_w, upper_w
