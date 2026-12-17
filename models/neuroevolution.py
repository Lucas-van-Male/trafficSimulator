"""Neuroevolution: a genetic algorithm evolves the weights of small neural networks.

Every iteration (= generation) 40 cars drive, each with its own network.
The best ones survive unchanged (elitism); the rest of the next generation
are children: a mix of two good parents (crossover) plus small random
changes (mutation). No gradients, no backpropagation.
"""
import numpy as np

from trafficSimulator.racing.model_api import DrivingModel
from trafficSimulator.ai.network import PopulationBrain, random_genomes, next_generation


class Neuroevolution(DrivingModel):
    name = "Neuroevolution (genetic algorithm)"
    description = ("40 networks per generation; the best survive, the rest are "
                   "mixed and mutated copies of good parents.")

    # Settings you can change
    POPULATION = 40
    HIDDEN = 16
    ELITE = 4
    MUTATION_RATE = 0.12     # share of weights changed in a child
    MUTATION_SCALE = 0.25    # how much they change

    def setup(self, n_obs, n_actions, obs_names, action_names):
        self.rng = np.random.default_rng()
        self.shape = (n_obs, self.HIDDEN, n_actions)
        size = PopulationBrain.genome_size(*self.shape)
        self.brain = PopulationBrain(*self.shape, random_genomes(self.POPULATION, size, self.rng))
        self.last = None

    def population_size(self):
        return self.POPULATION

    def act(self, obs, alive):
        out, hidden = self.brain.forward(obs)
        self.last = (obs, hidden, out)
        return out

    def end_iteration(self, scores, info):
        new = next_generation(self.brain.genomes, scores, self.rng, elite=self.ELITE,
                              mutation_rate=self.MUTATION_RATE, mutation_scale=self.MUTATION_SCALE)
        self.best_genome = self.brain.genomes[int(np.argmax(scores))].copy()
        self.brain.set_genomes(new)
        return {"mutation rate": self.MUTATION_RATE}

    def inspect(self, i):
        if self.last is None:
            return None
        obs, hidden, out = self.last
        return {"activations": [obs[i], hidden[i], out[i]],
                "weights": [self.brain.W1[i], self.brain.W2[i]]}

    def save(self, path):
        np.save(f"{path}.npy", self.brain.genomes)

    def load(self, path):
        genomes = np.load(f"{path}.npy")
        if genomes.shape[1] != self.brain.genomes.shape[1]:
            raise ValueError("Saved brains have a different network size")
        self.brain.set_genomes(genomes[:self.POPULATION])
