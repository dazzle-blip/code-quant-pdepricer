class Scheme:
    """The finite difference schema implementation. Solves each timestep for the interior nodes.
    """

    def supports(self, ndim):
        raise NotImplementedError

    def rannacher_scheme(self):
        """The fully implict version of the scheme to use on Rannacher steps."""
        raise NotImplementedError

    def step(self, known, target, operator):
        """Takes the known timeslice, applies the operator and calculates the target timeslice."""
        raise NotImplementedError
