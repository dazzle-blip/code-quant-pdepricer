class Interpolator:
    """Interpolates between known points."""

    def interpolate(self, x, points, values):
        """Value at x from the values at points, points must be increasing."""
        raise NotImplementedError
