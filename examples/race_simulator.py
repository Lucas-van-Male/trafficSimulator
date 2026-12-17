"""Interactive autonomous-driving simulator on random race tracks.

Run:  py -3.12 examples\\race_simulator.py

Pick a model from the list (every file in the models/ folder), build a track,
press Start. Write your own model by copying models/template_my_model.py.
"""
from pathlib import Path

from trafficSimulator.racing.race_window import RaceWindow

ROOT = Path(__file__).resolve().parent.parent
win = RaceWindow(models_dir=ROOT / "models", saved_dir=ROOT / "saved")
win.show()
