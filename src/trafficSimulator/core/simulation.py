import math
import random
from types import SimpleNamespace

from .vehicle_generator import VehicleGenerator
from .geometry.quadratic_curve import QuadraticCurve
from .geometry.cubic_curve import CubicCurve
from .geometry.line_segment import LineSegment
from .vehicle import Vehicle


LOOKAHEAD = 80.0        # m: how far ahead a car looks over segment boundaries
REQUEST_DISTANCE = 40.0 # m: ask the intersection for right of way this close to it
STOP_LINE_GAP = 3.0     # m: virtual obstacle sits this far behind the line end
COMFORT_DECEL = 2.0     # m/s^2: used to slow down smoothly before corners


def point_on_route(segments, path, index, x):
    """World point at distance x along segment path[index]; negative x walks
    back onto earlier segments of the path."""
    while x < 0 and index > 0:
        index -= 1
        x += segments[path[index]].length
    seg = segments[path[index]]
    return seg.get_point(min(max(x / seg.length, 0.0), 1.0))


def route_pose(segments, path, index, x, length):
    """(front point, heading) of a vehicle whose front bumper is at x.

    The heading points from the rear bumper to the front bumper, so in a
    curve the car body follows the road instead of sticking out.
    """
    front = point_on_route(segments, path, index, x)
    rear = point_on_route(segments, path, index, x - length)
    dx, dy = front[0] - rear[0], front[1] - rear[1]
    if dx * dx + dy * dy < 1e-6:
        seg = segments[path[index]]
        return front, float(seg.get_heading(min(max(x / seg.length, 0.0), 1.0)))
    return front, math.atan2(dy, dx)


class Simulation:
    def __init__(self):
        self.segments = []
        self.vehicles = {}
        self.vehicle_generator = []

        # Optional city features (left empty by the original examples)
        self.next_segments = {}   # segment index -> [(next segment index, weight)]
        self.intersections = []
        self.city = None
        self.ego = None

        self.t = 0.0
        self.frame_count = 0
        self.dt = 1/60


    def add_vehicle(self, veh):
        self.vehicles[veh.id] = veh
        if len(veh.path) > 0:
            self.extend_route(veh)
            self.segments[veh.path[0]].add_vehicle(veh)

    def add_segment(self, seg):
        self.segments.append(seg)

    def add_vehicle_generator(self, gen):
        self.vehicle_generator.append(gen)


    def create_vehicle(self, **kwargs):
        veh = Vehicle(kwargs)
        self.add_vehicle(veh)

    def create_segment(self, *args):
        seg = LineSegment(args)
        self.add_segment(seg)

    def create_quadratic_bezier_curve(self, start, control, end):
        cur = QuadraticCurve(start, control, end)
        self.add_segment(cur)

    def create_cubic_bezier_curve(self, start, control_1, control_2, end):
        cur = CubicCurve(start, control_1, control_2, end)
        self.add_segment(cur)

    def create_vehicle_generator(self, **kwargs):
        gen = VehicleGenerator(kwargs)
        self.add_vehicle_generator(gen)


    # ---------------------------------------------------------------- routing
    def extend_route(self, veh, ahead=2):
        """Make sure the vehicle always knows its next `ahead` segments.

        Choosing early means a car knows if it will turn before it reaches the
        intersection, so it can slow down for the corner in time.
        """
        while len(veh.path) - veh.current_road_index <= ahead:
            options = self.next_segments.get(veh.path[-1])
            if not options:
                return
            segs, weights = zip(*options)
            veh.path.append(random.choices(segs, weights)[0])

    def upcoming(self, veh, max_segments=4):
        """Yield (segment index, distance from the vehicle to its start)."""
        dist = self.segments[veh.path[veh.current_road_index]].length - veh.x
        for k in range(veh.current_road_index + 1,
                       min(len(veh.path), veh.current_road_index + 1 + max_segments)):
            yield veh.path[k], dist
            dist += self.segments[veh.path[k]].length

    # --------------------------------------------------------------- leaders
    def lead_for(self, veh, seg_index):
        """What a first-on-its-segment vehicle reacts to (or None)."""
        segment = self.segments[seg_index]

        # Right of way: stop at the line unless the intersection lets us in
        inter = getattr(segment, "approach_to", None)
        if inter is not None and segment.length - veh.x < REQUEST_DISTANCE:
            if not inter.request(seg_index, veh.id, self.t):
                return SimpleNamespace(x=segment.length + STOP_LINE_GAP, v=0.0, l=0.0)

        # Otherwise follow the last car on the road(s) ahead, if close enough
        for idx, dist in self.upcoming(veh):
            if dist > LOOKAHEAD:
                break
            ahead = self.segments[idx].vehicles
            if ahead:
                lead = self.vehicles[ahead[-1]]
                return SimpleNamespace(x=veh.x + dist + lead.x, v=lead.v, l=lead.l)
        return None

    def apply_speed_limits(self, veh):
        """Slow down smoothly before (and through) corners."""
        limit = veh._v_max
        current = self.segments[veh.path[veh.current_road_index]]
        own = getattr(current, "speed_limit", None)
        if own:
            limit = min(limit, own)
        for idx, dist in self.upcoming(veh, max_segments=2):
            nxt = getattr(self.segments[idx], "speed_limit", None)
            if nxt:
                # Highest speed from which we can still brake to `nxt` in `dist`
                limit = min(limit, math.sqrt(nxt * nxt + 2 * COMFORT_DECEL * dist))
        # speed_factor < 1 lets a driver go slower than allowed (random behaviour)
        veh.v_max = max(limit * getattr(veh, "speed_factor", 1.0), 0.5)

    def vehicle_pose(self, veh):
        return route_pose(self.segments, veh.path, veh.current_road_index, veh.x, veh.l)

    # ---------------------------------------------------------------- update
    def run(self, steps):
        for _ in range(steps):
            self.update()

    def update(self):
        # Update vehicles
        for seg_index, segment in enumerate(self.segments):
            for i, vehicle_id in enumerate(segment.vehicles):
                veh = self.vehicles[vehicle_id]
                if self.next_segments:
                    self.apply_speed_limits(veh)
                    lead = self.vehicles[segment.vehicles[i-1]] if i > 0 \
                        else self.lead_for(veh, seg_index)
                else:
                    lead = self.vehicles[segment.vehicles[i-1]] if i > 0 else None
                veh.update(lead, self.dt)

        # Check roads for out of bounds vehicle
        for segment in self.segments:
            # If road has no vehicles, continue
            if len(segment.vehicles) == 0: continue
            # If not
            vehicle_id = segment.vehicles[0]
            vehicle = self.vehicles[vehicle_id]
            # If first vehicle is out of road bounds
            if vehicle.x >= segment.length:
                # Leaving an intersection gives right of way back
                inter = getattr(segment, "intersection", None)
                if inter is not None:
                    inter.release(vehicle_id)
                # If vehicle has a next road
                if vehicle.current_road_index + 1 < len(vehicle.path):
                    # Update current road to next road
                    vehicle.current_road_index += 1
                    self.extend_route(vehicle)
                    # Add it to the next road
                    next_road_index = vehicle.path[vehicle.current_road_index]
                    self.segments[next_road_index].vehicles.append(vehicle_id)
                    # Keep the overshoot so the car does not jump backwards
                    vehicle.x -= segment.length
                else:
                    # Reset vehicle properties
                    vehicle.x = 0
                # In all cases, remove it from its road
                segment.vehicles.popleft()

        # Update vehicle generators
        for gen in self.vehicle_generator:
            gen.update(self)
        # Increment time
        self.t += self.dt
        self.frame_count += 1
