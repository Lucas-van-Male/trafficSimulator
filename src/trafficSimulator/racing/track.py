"""Random race tracks: a closed, smooth circuit generated from a seed.

How it works:
  1. Put ~16 control points around a circle, each at a random distance from
     the centre (this creates the bends).
  2. Draw a smooth closed curve (periodic cubic spline) through them.
  3. Resample it at 1 m steps; left and right edges are offset by half the width.
  4. Reject and retry if a curve is too tight for the road width (the edges
     would fold over) or two parts of the track come too close together.
The same seed always gives the same track, so models can be compared fairly.
"""
import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

SPACING = 1.0        # m between centre-line samples
WALL_SPACING = 2.0   # m between edge points used as sensor walls
GRID = 25.0          # m: spatial grid used to find nearby walls quickly


class Track:
    def __init__(self, center, width, seed):
        self.seed = seed
        self.width = width
        self.center = center                          # (N, 2)
        self.n = len(center)
        nxt = np.roll(center, -1, axis=0)
        prv = np.roll(center, 1, axis=0)
        tang = nxt - prv
        self.tangent = tang / np.linalg.norm(tang, axis=1, keepdims=True)
        # y points down on screen, so (-ty, tx) is the driver's right
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)
        self.left = center - self.normal * width / 2
        self.right = center + self.normal * width / 2
        seg = np.linalg.norm(nxt - center, axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])  # distance along track
        self.length = float(seg.sum())
        self.heading = np.arctan2(self.tangent[:, 1], self.tangent[:, 0])
        self.tree = cKDTree(center)

        # Walls (edges) for the ray sensors, bucketed in a grid for speed
        step = max(1, int(round(WALL_SPACING / SPACING)))
        walls = []
        for edge in (self.left, self.right):
            pts = edge[::step]
            walls.append(np.concatenate([pts, np.roll(pts, -1, axis=0)], axis=1))
        self.walls = np.concatenate(walls)
        self._grid = {}
        mids = (self.walls[:, :2] + self.walls[:, 2:]) / 2
        for i, (x, y) in enumerate(mids):
            self._grid.setdefault((int(x // GRID), int(y // GRID)), []).append(i)
        self._grid = {k: np.array(v) for k, v in self._grid.items()}

    # ---------------------------------------------------------------- queries
    def walls_near(self, point, radius):
        cx, cy = int(point[0] // GRID), int(point[1] // GRID)
        r = int(math.ceil(radius / GRID))
        idx = [self._grid[(cx + i, cy + j)] for i in range(-r, r + 1) for j in range(-r, r + 1)
               if (cx + i, cy + j) in self._grid]
        if not idx:
            return np.zeros((0, 4))
        return self.walls[np.concatenate(idx)]

    def locate(self, points):
        """Nearest centre-line index and signed sideways offset (+ = right)."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        _, idx = self.tree.query(points)
        lateral = np.einsum("ij,ij->i", points - self.center[idx], self.normal[idx])
        return idx, lateral

    def pose_at(self, s, lateral=0.0):
        """World point and heading at distance s along the track (wraps)."""
        s = np.mod(s, self.length)
        i = np.searchsorted(self.s, s, side="right") - 1
        j = (i + 1) % self.n
        seg = np.where(j == 0, self.length - self.s[i], self.s[j] - self.s[i])
        t = ((s - self.s[i]) / np.maximum(seg, 1e-9))[..., None]
        p = self.center[i] * (1 - t) + self.center[j] * t
        nrm = self.normal[i]
        return p + nrm * np.asarray(lateral)[..., None], self.heading[i]

    @property
    def bounds(self):
        lo = np.minimum(self.left.min(axis=0), self.right.min(axis=0))
        hi = np.maximum(self.left.max(axis=0), self.right.max(axis=0))
        return lo[0], lo[1], hi[0], hi[1]


def _smooth_loop(points, spacing=SPACING):
    closed = np.vstack([points, points[:1]])
    chord = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(chord)])
    spline = CubicSpline(t, closed, bc_type="periodic")
    dense_t = np.linspace(0, t[-1], int(t[-1] / 0.25) + 1)[:-1]
    dense = spline(dense_t)
    d = np.linalg.norm(np.diff(np.vstack([dense, dense[:1]]), axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(d)])
    total = arc[-1]
    n = int(total / spacing)
    target = np.linspace(0, total, n, endpoint=False)
    loop = np.vstack([dense, dense[:1]])
    return np.stack([np.interp(target, arc, loop[:, 0]), np.interp(target, arc, loop[:, 1])], axis=1)


def _is_valid(center, width):
    n = len(center)
    # 1. Tight curves: radius of curvature must stay well above half the width
    nxt, prv = np.roll(center, -1, axis=0), np.roll(center, 1, axis=0)
    h1 = np.arctan2(*(center - prv).T[::-1])
    h2 = np.arctan2(*(nxt - center).T[::-1])
    turn = np.abs((h2 - h1 + np.pi) % (2 * np.pi) - np.pi)  # per metre
    min_radius = SPACING / max(turn.max(), 1e-9)
    if min_radius < width / 2 + 4:
        return False
    # 2. Parts of the track that are far apart along it must not touch
    gap = width + 8
    pairs = cKDTree(center).query_pairs(gap, output_type="ndarray")
    if len(pairs):
        along = np.abs(pairs[:, 0] - pairs[:, 1])
        along = np.minimum(along, n - along) * SPACING
        if np.any(along > gap * 2.5):
            return False
    return True


def generate_track(seed=0, width=12.0, n_points=16, size=150.0, curviness=0.45):
    """Generate a random closed circuit. Higher curviness = wilder bends."""
    rng = np.random.default_rng(seed)
    for attempt in range(400):
        c = curviness * (0.97 ** (attempt // 10))   # calm down if it keeps failing
        angles = (np.arange(n_points) + rng.uniform(-0.35, 0.35, n_points)) * 2 * np.pi / n_points
        radii = size * (1 + rng.uniform(-c, c, n_points))
        pts = np.stack([np.cos(angles) * radii, np.sin(angles) * radii], axis=1)
        center = _smooth_loop(pts)
        if _is_valid(center, width):
            return Track(center, width, seed)
    raise RuntimeError(f"Could not generate a valid track for seed {seed}")
