"""Light containers for hydrodynamic and water-quality runs."""

class hydRun:
    def __init__(self, grid=None, dims=None, data=None, time=None):
        self.grid = grid
        self.dims = dims
        self.data = data
        self.time = time

class WQMRun:
    def __init__(self, dimensions=None, variables=None):
        self.dimensions = dimensions
        self.variables = variables
