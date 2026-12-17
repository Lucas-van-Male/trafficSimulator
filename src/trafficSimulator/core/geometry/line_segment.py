from .segment import Segment


class LineSegment(Segment):
    """A straight road (or polyline) through the given points.

    Segment is abstract; this provides the parametric functions so that
    straight roads can be instantiated. t runs from 0 (start) to 1 (end).
    """

    def compute_x(self, t):
        return float(self.get_point(t)[0])

    def compute_y(self, t):
        return float(self.get_point(t)[1])

    def _derivative(self, t, axis):
        # Constant along each straight piece; use the piece containing t
        n = len(self.points) - 1
        i = min(int(t * n), n - 1)
        return (self.points[i + 1][axis] - self.points[i][axis]) * n

    def compute_dx(self, t):
        return self._derivative(t, 0)

    def compute_dy(self, t):
        return self._derivative(t, 1)
