class Intersection:
    """Gives right of way at an intersection, one approach lane at a time.

    A vehicle near the end of an approach lane asks for permission
    (``request``). It may enter when:
      * the intersection is empty and its lane has waited the longest, or
      * cars from its own lane are already crossing and no other lane is waiting
        (so a short queue can follow its leader through without stopping).
    Permission is given back (``release``) once the vehicle has left the
    intersection. Waiting longest goes first, so no lane is blocked forever.
    """

    def __init__(self, center):
        self.center = center
        self.inside = set()   # ids of vehicles allowed in (crossing or about to)
        self.owner = None     # approach lane whose cars are currently crossing
        self.waiting = {}     # approach lane -> time it started waiting

    def request(self, lane, vehicle_id, t):
        if vehicle_id in self.inside:
            return True

        self.waiting.setdefault(lane, t)
        longest_waiting = min(self.waiting, key=self.waiting.get)

        empty_and_my_turn = not self.inside and longest_waiting == lane
        follow_leader = self.owner == lane and len(self.waiting) == 1

        if empty_and_my_turn or follow_leader:
            self.inside.add(vehicle_id)
            self.owner = lane
            del self.waiting[lane]
            return True
        return False

    def release(self, vehicle_id):
        self.inside.discard(vehicle_id)
        if not self.inside:
            self.owner = None
