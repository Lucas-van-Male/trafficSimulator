"""Random driver: presses random pedals and turns the wheel randomly.

The lowest baseline. Any model that learns anything should beat it.
"""
import numpy as np

from trafficSimulator.racing.model_api import DrivingModel


class RandomDriver(DrivingModel):
    name = "Random driver (baseline)"
    description = "10 cars doing random actions. Shows what 'no intelligence' scores."

    def setup(self, n_obs, n_actions, obs_names, action_names):
        self.rng = np.random.default_rng()

    def population_size(self):
        return 10

    def act(self, obs, alive):
        return self.rng.uniform(-1, 1, (len(obs), 2)) * [0.6, 1.0] + [0, 0.3]
