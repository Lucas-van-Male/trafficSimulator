"""The interface every driving model implements.

Put a .py file in the `models/` folder with a class that inherits from
DrivingModel, and it appears in the simulator's model list.

The simulator runs in ITERATIONS. Each iteration:

    model.start_iteration(iteration)
    n = model.population_size()          # how many cars drive this iteration
    obs = env.reset(n)
    until every car is done (or time is up):
        actions = model.act(obs, alive)               # you decide
        next_obs, rewards, dones = env.step(actions)
        model.observe(obs, actions, rewards, next_obs, dones)   # optional, for RL
        obs = next_obs
    model.end_iteration(scores, info)    # learn from the results

Population methods (neuroevolution, CEM, ...) use many cars and learn in
end_iteration. Reinforcement learning (Q-learning, policy gradients, ...)
can use 1 or more cars and learn in observe() every step.

The car's only view is a camera in its grill: 100 degrees wide, 21 columns
(every 5 degrees, from -50 = left edge of the image to +50 = right edge).
Observations (obs[i] for car i), all scaled to roughly [-1, 1]:
    0-20  : depth per camera column: 0 = touching, 1 = nothing within 80 m
    21-41 : closing speed per column (how fast that depth shrinks), / max speed
    42    : own speed / max speed           (speedometer, not the camera)
    43    : current steering angle / max    (steering wheel, not the camera)
Use N_RAYS and RAY_ANGLES from trafficSimulator.racing.env instead of
hard-coding these numbers, so your model keeps working if the camera changes.
Actions (actions[i]):
    0 : steering  -1 = full left, +1 = full right
    1 : pedal     -1 = full brake, +1 = full gas
Reward per step: metres of track progress (negative when driving backwards).
Score per car (end of iteration):
    did not finish -> metres of track covered
    finished       -> race distance + 10 points per second faster than the time limit
so getting further is always better, and once cars finish, faster is better.

The car never knows the track, its position, or the other cars. It cannot see
beside or behind itself. Track edges are 1 m high walls; touching one = crash.
"""
import numpy as np


class DrivingModel:
    #: Shown in the model list
    name = "Unnamed model"
    #: One or two sentences shown under the model list
    description = ""

    def setup(self, n_obs, n_actions, obs_names, action_names):
        """Called once before the first iteration (and on 'Reset model')."""

    def population_size(self):
        """How many cars to drive in the next iteration."""
        return 1

    def start_iteration(self, iteration):
        """Called before each iteration (iteration starts at 1)."""

    def act(self, obs, alive):
        """Return actions (n_cars, 2) in [-1, 1] for the observations (n_cars, n_obs).

        `alive` (n_cars,) is False for cars that already crashed/finished;
        their actions are ignored.
        """
        raise NotImplementedError

    def observe(self, obs, actions, rewards, next_obs, dones):
        """Optional: called after every step (useful for reinforcement learning)."""

    def end_iteration(self, scores, info):
        """Learn from the iteration. scores: (n_cars,) see the module docstring.

        info has: 'status' (how each car ended: finished/crashed/hit wall/
        too slow/driving), 'best_lap' (seconds or None per car).
        May return a dict of extra numbers to show in the simulator.
        """

    def inspect(self, i):
        """Optional: show the inside of car i's model in the simulator.

        Return None, or a dict for a neural network:
            {"activations": [inputs, hidden1, ..., outputs],   # 1-D arrays
             "weights": [W1, W2, ...]}                          # W shape (out, in)
        """
        return None

    def save(self, path):
        """Optional: save the model (path without extension)."""
        raise NotImplementedError("This model cannot be saved")

    def load(self, path):
        """Optional: load what save() wrote."""
        raise NotImplementedError("This model cannot be loaded")


def mlp_forward(x, weights, biases):
    """Small helper: tanh multi-layer network for a batch (or population).

    x: (N, in); weights[k]: (N, out, in) per car or (out, in) shared.
    Returns the output and the list of all layer activations.
    """
    acts = [x]
    for W, b in zip(weights, biases):
        if W.ndim == 3:
            x = np.tanh(np.einsum("noi,ni->no", W, x) + b)
        else:
            x = np.tanh(x @ W.T + b)
        acts.append(x)
    return x, acts
