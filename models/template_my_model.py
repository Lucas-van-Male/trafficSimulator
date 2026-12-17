"""TEMPLATE: copy this file to start your own model.

    1. Copy this file in the models/ folder, e.g. to  models/my_model.py
    2. Change the class name and `name` below
    3. In the simulator press "Reload models" and pick it from the list

This example is a complete (simple) learning model: a HILL CLIMBER.
It drives ONE car with a linear policy  action = tanh(W @ obs + b).
After every iteration it keeps the change to W if the score improved,
otherwise it goes back and tries a different random change.

What you get each step (obs[i] for car i, see trafficSimulator/racing/model_api.py):
    obs[i, 0:21]  grill camera depth, 21 columns -50..+50 deg   (0 = touching, 1 = free)
    obs[i, 21:42] closing speed per column
    obs[i, 42]    own speed
    obs[i, 43]    steering angle
What you return: actions (n_cars, 2) in [-1, 1]:  [steering, pedal]
"""
import numpy as np

from trafficSimulator.racing.model_api import DrivingModel


class MyModel(DrivingModel):
    name = "My model (template: hill climber)"
    description = "One car, linear policy, keeps random changes that improve the score."

    STEP_SIZE = 0.3   # how big the random changes are

    def setup(self, n_obs, n_actions, obs_names, action_names):
        # Called once at the start (and when you press "Reset model")
        self.rng = np.random.default_rng()
        self.W = np.zeros((n_actions, n_obs))
        self.b = np.array([0.0, 0.3])          # start by gently pressing the gas
        self.best = (self.W.copy(), self.b.copy(), -np.inf)
        self.last_obs = None

    def population_size(self):
        return 1                                # one car per iteration

    def start_iteration(self, iteration):
        if iteration > 1:
            # Try a random variation of the best policy so far
            W, b, _ = self.best
            self.W = W + self.rng.normal(0, self.STEP_SIZE, W.shape)
            self.b = b + self.rng.normal(0, self.STEP_SIZE, b.shape)

    def act(self, obs, alive):
        self.last_obs = obs
        return np.tanh(obs @ self.W.T + self.b)

    def observe(self, obs, actions, rewards, next_obs, dones):
        # Called every step. A reinforcement-learning model would learn here
        # (e.g. update a Q-table or store experience). The hill climber doesn't need it.
        pass

    def end_iteration(self, scores, info):
        score = scores[0]
        if score > self.best[2]:
            self.best = (self.W.copy(), self.b.copy(), score)
        return {"best so far": self.best[2]}   # shown in the simulator

    def inspect(self, i):
        # Optional: lets the simulator draw your "brain" (here: one layer)
        if self.last_obs is None:
            return None
        out = np.tanh(self.last_obs[i] @ self.W.T + self.b)
        return {"activations": [self.last_obs[i], out], "weights": [self.W]}
