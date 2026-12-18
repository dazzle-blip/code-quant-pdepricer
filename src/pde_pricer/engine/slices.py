class Slices:
    """Slices along an axis."""

    ALL = slice(None)         # Every node
    BELOW = slice(None, -2)   # Aligns to previous index
    INNER = slice(1, -1)      # Aligns to slice of the interior grid.
    ABOVE = slice(2, None)    # Aligns to the following index
