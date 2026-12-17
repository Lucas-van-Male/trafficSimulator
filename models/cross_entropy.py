"""Cross-Entropy Method (CEM): a different way to search for good weights.

Instead of breeding individuals, CEM keeps ONE "recipe": an average network
plus how much each weight may vary. Each iteration it samples 40 networks
from that recipe, keeps the best 20 %, and moves the recipe towards them.
Compare its learning curve with neuroevolution on the same track!
"""
import numpy as np

from trafficSimulator.racing.model_api import DrivingModel
from trafficSimulator.ai.network import PopulationBrain


class CrossEntropy(DrivingModel):
    name = "Cross-Entropy Method"
    description = ("Samples 40 networks around an average, then moves the average "
                   "towards the best 20%.")

    POPULATION = 40
    HIDDEN = 16
    ELITE_SHARE = 0.2
    START_STD = 0.6
    MIN_STD = 0.02          # keep a little exploration forever

    def setup(self, n_obs, n_actions, obs_names, action_names):
        self.rng = np.random.default_rng()
        self.shape = (n_obs, self.HIDDEN, n_actions)
        size = PopulationBrain.genome_size(*self.shape)
        self.mean = np.zeros(size)
        self.std = np.full(size, self.START_STD)
        self.brain = PopulationBrain(*self.shape, np.zeros((self.POPULATION, size)))
        self.last = None

    def population_size(self):
        return self.POPULATION

    def start_iteration(self, iteration):
        samples = self.mean + self.std * self.rng.standard_normal((self.POPULATION, len(self.mean)))
        samples[0] = self.mean          # always also try the average itself
        self.brain.set_genomes(samples)

    def act(self, obs, alive):
        out, hidden = self.brain.forward(obs)
        self.last = (obs, hidden, out)
        return out

    def end_iteration(self, scores, info):
        k = max(2, int(self.POPULATION * self.ELITE_SHARE))
        elite = self.brain.genomes[np.argsort(-scores)[:k]]
        self.mean = 0.7 * elite.mean(axis=0) + 0.3 * self.mean
        self.std = np.maximum(0.7 * elite.std(axis=0) + 0.3 * self.std, self.MIN_STD)
        return {"avg std": float(self.std.mean())}

    def inspect(self, i):
        if self.last is None:
            return None
        obs, hidden, out = self.last
        return {"activations": [obs[i], hidden[i], out[i]],
                "weights": [self.brain.W1[i], self.brain.W2[i]]}

    def save(self, path):
        np.savez(f"{path}.npz", mean=self.mean, std=self.std)

    def load(self, path):
        data = np.load(f"{path}.npz")
        self.mean, self.std = data["mean"], data["std"]
