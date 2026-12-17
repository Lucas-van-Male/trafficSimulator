"""Makes traffic unpredictable, so the AI cannot rely on others behaving well.

Each traffic car, at random moments:
  * brakes hard to a full stop for a few seconds (e.g. a cat on the road),
  * slows down for a while (driver looking at their phone),
  * otherwise drives normally (with its own preferred speed and time gap).
Traffic also never sees the AI cars, so it will not give way to them.
"""


class TrafficChaos:
    def __init__(self, rng, hard_brake_rate=1 / 45, slow_down_rate=1 / 20):
        self.rng = rng
        self.hard_brake_rate = hard_brake_rate   # events per second per car
        self.slow_down_rate = slow_down_rate
        self.until = {}                          # vehicle id -> time event ends

    def reset(self):
        self.until.clear()

    def update(self, sim, dt):
        for veh in sim.vehicles.values():
            if sim.t < self.until.get(veh.id, 0.0):
                continue
            veh.speed_factor = 1.0
            r = self.rng.random()
            if r < self.hard_brake_rate * dt:
                veh.speed_factor = 0.02                     # emergency stop
                self.until[veh.id] = sim.t + self.rng.uniform(1.5, 4.0)
            elif r < (self.hard_brake_rate + self.slow_down_rate) * dt:
                veh.speed_factor = self.rng.uniform(0.35, 0.75)
                self.until[veh.id] = sim.t + self.rng.uniform(3.0, 8.0)
