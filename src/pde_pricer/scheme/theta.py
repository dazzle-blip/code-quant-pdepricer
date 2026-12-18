import numpy as np
from pde_pricer.scheme.base import Scheme


class ThetaScheme(Scheme):
    """1D theta method"""

    def __init__(self, theta=0.5):
        """theta result aligns with, 0 explicit, 1 implicit, 0.5 Crank-Nicolson."""
        self._theta = theta

    def supports(self, ndim):
        return ndim == 1

    def rannacher_scheme(self):
        """The fully implicit version, for Rannacher steps."""
        return ThetaScheme(theta=1.0)

    def step(self, known, target, operator):
        dt = known.time - target.time
        period = (target.time, known.time)   # (t1, t2) of the step being solved

        # Right-hand side at the interior nodes: V_known + (1 - theta) * dt * L(V_known)
        d = known.values[known.interior].copy()

        if self._theta != 1:   # if not fully implicit, we calculated explicit part.
            dV_dtau = operator.explicit(known, period)
            d += (1 - self._theta) * dt * dV_dtau[known.interior]

        if self._theta == 0:   # fully explicit: the matrix is the identity, nothing to solve
            target.values[target.interior] = d
            return

        # Matrix on the unknown target values: I - theta * dt * L, as three diagonals
        a, b, c = operator.diagonals(target, 0, period)   # 1D: the only axis_index
        a, b, c = -self._theta * dt * a, 1 - self._theta * dt * b, -self._theta * dt * c

        # The two edge values of target are already known
        target.values[target.interior] = self.solve_implicit(
            d, a, b, c, target.values[0], target.values[-1], axis_index=0)

    @staticmethod
    def solve_implicit(d, a, b, c, low, high, axis_index):
        """Solve the tridiagonal problem (a, b, c) x = d along an axis.

        It is repeated at every position of the other axes.
        Low and high are the boundary values at the two ends of the axis.
        """
        d = np.moveaxis(d, axis_index, 0).copy()   # solve axis first
        a, b, c = (np.moveaxis(x, axis_index, 0) for x in (a, b, c))
        d[0] -= a[0] * low
        d[-1] -= c[-1] * high
        return np.moveaxis(ThetaScheme.thomas(a, b, c, d), 0, axis_index)

    @staticmethod
    def thomas(a, b, c, d):
        """Solve a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i] along the first axis.

        The remaining axes are treated as independent systems that are solved.
        """
        n = d.shape[0]
        c_prime = np.zeros_like(d)
        d_prime = np.zeros_like(d)

        # Forward sweep: eliminate the sub-diagonal
        c_prime[0] = c[0] / b[0]
        d_prime[0] = d[0] / b[0]
        for i in range(1, n):
            denominator = b[i] - a[i] * c_prime[i - 1]
            c_prime[i] = c[i] / denominator
            d_prime[i] = (d[i] - a[i] * d_prime[i - 1]) / denominator

        # Back substitution
        x = np.zeros_like(d)
        x[-1] = d_prime[-1]
        for i in range(n - 2, -1, -1):
            x[i] = d_prime[i] - c_prime[i] * x[i + 1]
        return x
