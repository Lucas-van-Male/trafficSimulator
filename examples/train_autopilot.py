"""Watch AI cars learn to drive through a city with neuroevolution.

Run:            py -3.12 examples\\train_autopilot.py
Continue from a saved brain:
                py -3.12 examples\\train_autopilot.py --load best_brain.npy

Orange ghosts = the whole generation, red car = current leader, red lines =
what its sensors see. Tick "Fast training" to skip ahead many generations.
"""
import argparse

import numpy as np

from trafficSimulator import Simulation, build_city_grid
from trafficSimulator.ai.trainer import Trainer
from trafficSimulator.visualizer.training_window import TrainingWindow

parser = argparse.ArgumentParser()
parser.add_argument("--load", help="saved brain (.npy) to start from")
parser.add_argument("--population", type=int, default=40, help="AI cars per generation")
parser.add_argument("--traffic", type=int, default=24, help="number of traffic cars")
parser.add_argument("--save", default="best_brain.npy", help="where 'Save best brain' writes")
args = parser.parse_args()

sim = Simulation()
build_city_grid(sim, rows=4, cols=4, block=80.0, seed=7)

genome = np.load(args.load) if args.load else None
trainer = Trainer(sim, population=args.population, n_traffic=args.traffic, genome=genome)

win = TrainingWindow(trainer, save_path=args.save)
win.run()
win.show()
