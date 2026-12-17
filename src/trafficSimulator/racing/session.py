"""Runs a DrivingModel in a RaceEnv, iteration after iteration.

Also keeps the history (score per iteration) and a replay ("ghost") of the
best car of every iteration, so behaviour can be compared over time.
Can be used without the window, e.g. to train headless:

    session = Session(MyModel(), RaceEnv(generate_track(seed=1)))
    session.run_iterations(50)
"""
import importlib.util
import inspect as pyinspect
import time
import traceback
from pathlib import Path

import numpy as np

from .env import CRASH_REASONS
from .model_api import DrivingModel

GHOST_EVERY = 4   # record a ghost frame every 4 steps (15 per second)


class ModelError(Exception):
    pass


def load_models(folder):
    """Find every DrivingModel subclass in the .py files of `folder`.

    Returns {display name: (class, file path)} and a list of load errors.
    """
    found, errors = {}, []
    for path in sorted(Path(folder).glob("*.py")):
        if path.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"user_model_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for _, cls in pyinspect.getmembers(module, pyinspect.isclass):
                if issubclass(cls, DrivingModel) and cls is not DrivingModel \
                        and cls.__module__ == module.__name__:
                    found[f"{cls.name}  ({path.name})"] = (cls, path)
        except Exception as e:  # a broken file must not break the simulator
            errors.append(f"{path.name}: {type(e).__name__}: {e}")
    return found, errors


class Session:
    """auto_continue=True starts the next iteration immediately (headless use).
    With False, the session waits after each iteration (`waiting` = True)
    until start_iteration() is called, e.g. by a "Start next iteration" button.
    """

    def __init__(self, model, env, auto_continue=True):
        self.env = env
        self.error = None
        self.auto_continue = auto_continue
        self.waiting = False
        self.set_model(model)

    # ------------------------------------------------------------- control
    def set_model(self, model):
        self.model = model
        self.iteration = 0
        self.history = []     # dicts per iteration
        self.ghosts = {}      # iteration -> (frames (T, 3) x, y, heading of best car)
        self.best_ever = 0.0
        self.record_time = None       # fastest finish so far (s)
        self.record_iteration = None
        self.error = None
        self._call("setup", self.env.n_obs, self.env.n_actions,
                   list(self.env.obs_names), list(self.env.action_names))
        self.start_iteration()

    def set_env(self, env):
        """Switch track / settings; the model keeps what it learned.

        Lap records belong to a track, so they start over.
        """
        self.env = env
        self.record_time = None
        self.record_iteration = None
        # A finished iteration counts; an unfinished one is restarted on the new track
        self.start_iteration(next_number=self.waiting)

    def _call(self, name, *args):
        try:
            return getattr(self.model, name)(*args)
        except Exception:
            self.error = f"Error in your model's {name}():\n" + traceback.format_exc(limit=4)
            raise ModelError(self.error)

    def start_iteration(self, next_number=True):
        if next_number or self.iteration == 0:
            self.iteration += 1
        self.waiting = False
        self._call("start_iteration", self.iteration)
        n = int(self._call("population_size"))
        if n < 1:
            raise ModelError("population_size() must be at least 1")
        self.obs = self.env.reset(n)
        self.frames = []
        self.started = time.perf_counter()

    # ---------------------------------------------------------------- step
    def step(self):
        if self.waiting:
            return
        env = self.env
        actions = self._call("act", self.obs, env.alive.copy())
        actions = np.asarray(actions, dtype=float)
        if actions.shape != (env.n, 2):
            self.error = f"act() must return shape ({env.n}, 2), got {actions.shape}"
            raise ModelError(self.error)
        next_obs, rewards, dones, info = env.step(actions)
        self._call("observe", self.obs, actions, rewards, next_obs, dones)
        self.obs = next_obs
        if env.frame_count % GHOST_EVERY == 0:
            self.frames.append(np.column_stack([env.fronts, env.headings]).copy())
        if env.done:
            self.end_iteration()

    def run(self, steps):
        for _ in range(steps):
            self.step()

    def run_iterations(self, n, verbose=True):
        target = len(self.history) + n
        while len(self.history) < target:
            done_before = len(self.history)
            self.step()
            if verbose and len(self.history) > done_before:
                h = self.history[-1]
                lap = f"  fastest {h['fastest']:.1f}s ({h['finished']} finished)" if h["fastest"] else ""
                print(f"iteration {h['iteration']:4d}  furthest {h['best_distance']:6.0f} m  "
                      f"score best {h['best']:6.0f} avg {h['average']:6.0f}  "
                      f"crashed {h['crashed']:4.0%}{lap}", flush=True)

    def end_iteration(self):
        env = self.env
        scores = env.scores()
        status = list(env.status)
        laps = [env.best_lap(i) for i in range(env.n)]
        extra = self._call("end_iteration", scores, {"status": status, "best_lap": laps}) or {}

        best = int(np.argmax(scores))
        valid_laps = [l for l in laps if l is not None]
        finish = env.finish_time[~np.isnan(env.finish_time)]
        fastest = float(finish.min()) if len(finish) else None
        previous_record = self.record_time
        new_record = fastest is not None and (previous_record is None or fastest < previous_record)
        if new_record:
            self.record_time, self.record_iteration = fastest, self.iteration

        order = np.argsort(-scores)
        ranking = [{
            "car": int(i),
            "status": status[i],
            "distance": float(min(env.best_progress[i], env.cfg.laps * env.track.length)),
            "time": None if np.isnan(env.finish_time[i]) else float(env.finish_time[i]),
            "score": float(scores[i]),
        } for i in order[:5]]

        record = {
            "iteration": self.iteration,
            "best": float(scores[best]),
            "average": float(scores.mean()),
            "best_distance": float(env.best_progress.max()),
            "avg_distance": float(np.minimum(env.best_progress, env.cfg.laps * env.track.length).mean()),
            "laps_done": float(env.best_progress.max() / env.track.length),
            "best_lap": min(valid_laps) if valid_laps else None,
            "fastest": fastest,
            "previous_record": previous_record,
            "new_record": new_record,
            "crashed": float(np.mean([s in CRASH_REASONS for s in status])),
            "finished": int(sum(s == "finished" for s in status)),
            "ends": {k: status.count(k) for k in sorted(set(status))},
            "ranking": ranking,
            "cars": env.n,
            "time": env.t,
            "extra": extra,
        }
        self.history.append(record)
        self.best_ever = max(self.best_ever, record["best"])
        if self.frames:
            self.ghosts[self.iteration] = np.array([f[best] for f in self.frames])
        if self.auto_continue:
            self.start_iteration()
        else:
            self.waiting = True

    # -------------------------------------------------------------- queries
    def leader(self):
        env = self.env
        score = env.best_progress
        if env.alive.any():
            idx = np.flatnonzero(env.alive)
            return int(idx[np.argmax(score[idx])])
        return int(np.argmax(score))
