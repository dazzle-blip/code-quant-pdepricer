class Axis:
    """Definition of an axis in the grid and what it represents and how it should be built"""

    def __init__(self, model, lower_boundary, upper_boundary, grid_spec=None):
        self.model = model
        self.lower_boundary = lower_boundary
        self.upper_boundary = upper_boundary
        self.grid_spec = grid_spec
        self.underlying = model.underlying
