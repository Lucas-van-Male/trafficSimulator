"""Start/finish straight like in Formula 1: one shared layout for the physics,
the top-down map and the 3D grill camera.

Distances are along the track: s = 0 is the start/finish line (the front edge of
the chequered line). Negative s is behind the line, where the grid is.
  - All cars start in pole position: the first grid box, START_BEHIND metres
    behind the line. (They are ghosts to each other, so they share that box,
    and every car gets the same, fair start.)
  - The race time stops the moment a car's front bumper reaches s = 0 again.
"""
import numpy as np

START_BEHIND = 2.0      # m between the front bumper on the grid and the line
CHEQUER_DEPTH = 1.5     # m: two rows of chequered squares, from s = 0 forwards
GRID_SLOTS = 8          # painted grid boxes, two staggered columns
SLOT_GAP = 6.0          # m between one box and the next (other column)
GANTRY_S = 14.0         # m after the line: the start-light gantry (far enough to be seen from the grid)
GANTRY_HEIGHT = 4.2     # m: underside of the gantry beam
WHITE = (240, 240, 240)


def slot_lateral(track, k):
    """Sideways offset of grid box k (+ = right); pole (k = 0) is on the left."""
    off = min(track.width / 4, 2.5)
    return off if k % 2 else -off


def slot_s(k):
    """Along-track position of the front bumper of a car in grid box k."""
    return -START_BEHIND - k * SLOT_GAP


def start_pose(track):
    """Front-bumper point and heading of a car in pole position."""
    (p,), (h,) = track.pose_at(np.array([slot_s(0)]), np.array([slot_lateral(track, 0)]))
    return p, h


def _quad(track, s0, s1, l0, l1):
    """Ground quad between along-track s0..s1 and sideways l0..l1, as (4, 2)."""
    s = np.array([s0, s1, s1, s0])
    lat = np.array([l0, l0, l1, l1])
    p, _ = track.pose_at(s, lat)
    return p


def ground_marks(track):
    """Flat paint on the asphalt: [(quad (4, 2), colour), ...]. Chequered line
    first, then the white grid boxes (a bar in front, short legs at the sides)."""
    marks = []
    cells = int(track.width)
    cell = track.width / cells
    rows = 2
    for r in range(rows):
        for c in range(cells):
            colour = (250, 250, 250) if (r + c) % 2 else (20, 20, 20)
            l0 = -track.width / 2 + c * cell
            s0 = r * CHEQUER_DEPTH / rows
            marks.append((_quad(track, s0, s0 + CHEQUER_DEPTH / rows, l0, l0 + cell), colour))
    half = 1.35   # half the width of a grid box
    for k in range(GRID_SLOTS):
        front = slot_s(k) + 0.5          # the bar is just in front of the car's nose
        mid = slot_lateral(track, k)
        marks.append((_quad(track, front - 0.25, front, mid - half, mid + half), WHITE))
        for side in (-1, 1):
            x = mid + side * half
            marks.append((_quad(track, front - 1.6, front, x - 0.12 * side, x), WHITE))
    return marks


def gantry_boxes(track):
    """Upright parts of the start gantry: [(footprint (4, 2), z0, z1, colour), ...]."""
    w = track.width / 2
    grey = (70, 72, 78)
    parts = []
    for side in (-1, 1):   # posts just outside the walls
        parts.append((_quad(track, GANTRY_S - 0.3, GANTRY_S + 0.3, side * (w + 0.6), side * (w + 1.2)),
                      0.0, GANTRY_HEIGHT + 0.8, grey))
    parts.append((_quad(track, GANTRY_S - 0.3, GANTRY_S + 0.3, -(w + 1.2), w + 1.2),
                  GANTRY_HEIGHT, GANTRY_HEIGHT + 0.8, grey))
    return parts


def gantry_lights(track, lit=0):
    """Five pairs of start lights on the grid side of the beam: [(quad (4, 3), colour)].
    lit = how many are red; 0 = lights out: away they go."""
    # Black light board behind the lights (slightly further away, so drawn first)
    (a, b), _ = track.pose_at(np.array([GANTRY_S - 0.31] * 2), np.array([-2.55, 2.55]))
    z0, z1 = GANTRY_HEIGHT - 0.05, GANTRY_HEIGHT + 0.83
    lights = [(np.array([(*a, z0), (*b, z0), (*b, z1), (*a, z1)]), (15, 15, 18))]
    s = GANTRY_S - 0.33
    for k in range(5):
        lat = (k - 2) * 1.1
        colour = (230, 20, 20) if k < lit else (60, 14, 14)
        for row in range(2):
            z0 = GANTRY_HEIGHT + 0.06 + row * 0.36
            (a, b), _ = track.pose_at(np.array([s, s]), np.array([lat - 0.2, lat + 0.2]))
            lights.append((np.array([(*a, z0), (*b, z0), (*b, z0 + 0.3), (*a, z0 + 0.3)]), colour))
    return lights
