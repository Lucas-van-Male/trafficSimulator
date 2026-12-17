# Driving models

Every `.py` file in this folder that contains a class inheriting from
`DrivingModel` shows up in the simulator's **Model** list.

```powershell
py -3.12 examples\race_simulator.py
```

## Included models

| File | Learns? | Idea |
|---|---|---|
| `neuroevolution.py` | yes | Genetic algorithm: 40 neural networks per generation, the best survive and breed. |
| `cross_entropy.py` | yes | Cross-Entropy Method: samples networks around an average and moves the average towards the best 20%. |
| `template_my_model.py` | yes | **Start here.** One car, linear policy, simple hill climbing. Fully commented. |
| `follow_the_gap.py` | no | Hand-written rules. A baseline your learning model should beat. |
| `random_driver.py` | no | Random actions. The lowest baseline. |

## Write your own

1. Copy `template_my_model.py` to e.g. `my_model.py`.
2. Rename the class and change `name`.
3. In the simulator press **Reload models** and pick it.

If your code raises an error, the simulator pauses and shows the error in red
in the Model panel. Fix the file, press **Reload models**, and try again.

### What your model gets and returns

```python
def act(self, obs, alive):      # obs: (n_cars, 24), alive: (n_cars,) bool
    return actions              # (n_cars, 2) in [-1, 1]: [steering, pedal]
```

| obs column | meaning |
|---|---|
| 0-10 | distance rays at -90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90 degrees (0 = touching, 1 = nothing within 80 m) |
| 11-21 | closing speed per ray: how fast that distance is shrinking (like radar) |
| 22 | own speed (1 = 108 km/h) |
| 23 | current steering angle (-1 full left, +1 full right) |

Steering: -1 = full left, +1 = full right. Pedal: -1 = full brake, +1 = full gas.

The car is fully **insulated**: it never gets the track shape, its position,
or anything about other cars except what its rays measure. Rays do not say
*what* they hit (kerb, cone or car), only how far away it is.

### The learning loop

```text
setup(...)                         once
repeat for every iteration:
    start_iteration(i)
    n = population_size()          how many cars this iteration
    act(...) / observe(...)        every step (60 per second)
    end_iteration(scores, info)    one score per car (see below)
```

**Score:** a car that does not finish scores the metres it covered. A car that
crosses the finish line scores the race distance plus 10 points for every
second it is faster than the time limit. So: further is better, and once
cars finish, a faster time is better.

- **Population methods** (evolution, CEM, ...): many cars, learn in `end_iteration`.
- **Reinforcement learning** (Q-learning, policy gradients, ...): learn in
  `observe(obs, actions, rewards, next_obs, dones)`. The reward is metres of
  progress in that step (negative when driving backwards).

### Optional extras
- `inspect(i)`: return `{"activations": [...], "weights": [...]}` and the
  simulator draws your network live for the red car.
- `end_iteration` may return a dict like `{"epsilon": 0.1}`, shown as "Model says".
- `save(path)` / `load(path)`: used by the Save/Load buttons (files go in `saved/`).

### Physics (so you know what you are controlling)
- Bicycle model: wheelbase 2.7 m, max steering 35 degrees, wheels turn at most 120 degrees/s.
- Max 30 m/s, 4 m/s² acceleration, 9 m/s² braking.
- Tyre grip 9 m/s²: steering harder than that makes the car **slide**. It
  turns less than the wheels point, runs wide and loses speed (skid marks).
- A car is out when a corner leaves the track (off track), it hits an obstacle
  or traffic car (crashed), it covers less than 8 m in a 5 s window (too slow:
  crawling, standing still or driving backwards), or it crosses the finish
  line after 1 lap (finished).

### Train without the window

```python
import sys; sys.path.insert(0, "models")   # so `import my_model` works
from trafficSimulator.racing.track import generate_track
from trafficSimulator.racing.env import RaceEnv, EnvConfig
from trafficSimulator.racing.session import Session
from my_model import MyModel

env = RaceEnv(generate_track(seed=1), EnvConfig(n_obstacles=10))
session = Session(MyModel(), env)
session.run_iterations(100)          # prints the score per iteration
```
