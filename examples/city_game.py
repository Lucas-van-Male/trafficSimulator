"""City driving game: your red car drives through a city grid on its own.

Run:  py -3.12 examples\\city_game.py

Controls (left panel): Run/Stop, speed, follow camera, debug lane paths.
Mouse: drag to look around, scroll to zoom.
"""
from trafficSimulator import Simulation, Window, build_city_grid, populate_city

sim = Simulation()

# 4 x 4 intersections = 3 x 3 city blocks, 80 m apart, one lane each way
build_city_grid(sim, rows=4, cols=4, block=80.0, seed=7)

# Your car (red) + AI traffic, all choosing random turns at intersections
populate_city(sim, n_traffic=14, ego=True, seed=7)

win = Window(sim)
win.run()
win.show()
