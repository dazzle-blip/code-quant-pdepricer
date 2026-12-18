import numpy as np
from pde_pricer.interpolator.base import Interpolator


class LinearInterpolator(Interpolator):
    """Linear interpolation between neighbouring points, using np.interp."""

    def interpolate(self, x, points, values):
        return np.interp(x, points, values)
