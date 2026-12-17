"""Small neural networks for a whole population, plus the genetic algorithm.

Every agent's brain is one row of numbers (its "genome"): all weights and
biases of a network  inputs -> hidden (tanh) -> outputs (tanh).
Evolution never uses gradients: it keeps the best genomes, mixes them
(crossover) and adds small random changes (mutation).
"""
import numpy as np


class PopulationBrain:
    def __init__(self, n_inputs, n_hidden, n_outputs, genomes):
        self.n_inputs, self.n_hidden, self.n_outputs = n_inputs, n_hidden, n_outputs
        self.set_genomes(genomes)

    @staticmethod
    def genome_size(n_inputs, n_hidden, n_outputs):
        return n_hidden * n_inputs + n_hidden + n_outputs * n_hidden + n_outputs

    def set_genomes(self, genomes):
        self.genomes = np.asarray(genomes, dtype=float)
        P, I, H, O = len(self.genomes), self.n_inputs, self.n_hidden, self.n_outputs
        g, i = self.genomes, 0
        self.W1 = g[:, i:i + H * I].reshape(P, H, I); i += H * I
        self.b1 = g[:, i:i + H];                      i += H
        self.W2 = g[:, i:i + O * H].reshape(P, O, H); i += O * H
        self.b2 = g[:, i:i + O]

    def forward(self, x):
        """x: (P, inputs) -> outputs (P, outputs) in [-1, 1], hidden (P, hidden)."""
        hidden = np.tanh(np.einsum("phi,pi->ph", self.W1, x) + self.b1)
        out = np.tanh(np.einsum("poh,ph->po", self.W2, hidden) + self.b2)
        return out, hidden


def random_genomes(size, genome_size, rng, scale=0.6):
    return rng.normal(0.0, scale, (size, genome_size))


def next_generation(genomes, fitness, rng, elite=4, mutation_rate=0.12,
                    mutation_scale=0.25, tournament=3):
    """Create the next population from the current one and its scores."""
    P, n = genomes.shape
    order = np.argsort(-fitness)

    # Elitism: the best brains survive unchanged, so good solutions are never lost
    children = [genomes[i].copy() for i in order[:elite]]

    pool = order[:max(2, P // 2)]  # only the better half may become parents

    def pick_parent():
        contenders = rng.choice(pool, size=tournament, replace=False)
        return genomes[contenders[np.argmax(fitness[contenders])]]

    while len(children) < P:
        mum, dad = pick_parent(), pick_parent()
        # Crossover: every weight comes from one of the two parents
        child = np.where(rng.random(n) < 0.5, mum, dad)
        # Mutation: change a few weights a little bit
        mutate = rng.random(n) < mutation_rate
        child = child + mutate * rng.normal(0.0, mutation_scale, n)
        children.append(child)

    return np.array(children)
