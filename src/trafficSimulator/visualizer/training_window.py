"""Window that shows neuroevolution training live.

* orange ghost cars: the whole population of the current generation
* red car + red lines: the leading car and what its sensors see
* panel: generation stats, learning curve, and the leader's brain at work
"""
import math
import time
from types import SimpleNamespace

import dearpygui.dearpygui as dpg

from .window import Window
from .city_renderer import draw_car
from ..ai.sensors import RAY_ANGLES, RAY_RANGE
from ..ai.trainer import CAR_LENGTH, N_RAYS

AGENT_COLOR = (255, 140, 0)
LEADER_COLOR = (220, 30, 30)
BRAIN_W, BRAIN_H = 280, 330


class TrainingWindow(Window):
    follow_label = "Follow best car"

    def __init__(self, trainer, save_path="best_brain.npy"):
        self.trainer = trainer
        self.fast = False
        self.show_all_rays = False
        self.save_path = save_path
        self.plotted = 0
        super().__init__(trainer.sim)
        dpg.set_viewport_title("Autopilot training - neuroevolution")

    # ----------------------------------------------------------- hooks
    def has_follow_target(self):
        return True

    def follow_position(self):
        return self.trainer.fronts[self.trainer.leader()]

    def step(self, n):
        if self.fast:
            # Train as much as fits in ~50 ms, then draw one frame
            end = time.perf_counter() + 0.05
            while time.perf_counter() < end:
                self.trainer.update()
        else:
            self.trainer.run(n)

    # ---------------------------------------------------------- panels
    def create_extra_panels(self):
        with dpg.collapsing_header(label="Training", default_open=True):
            dpg.add_checkbox(label="Fast training", tag="FastCheckbox",
                             callback=lambda: setattr(self, "fast", dpg.get_value("FastCheckbox")))
            dpg.add_checkbox(label="Show rays of all cars", tag="AllRaysCheckbox",
                             callback=lambda: setattr(self, "show_all_rays", dpg.get_value("AllRaysCheckbox")))
            with dpg.table(header_row=False):
                dpg.add_table_column()
                dpg.add_table_column()
                for label, tag in (("Generation:", "GenText"), ("Still driving:", "AliveText"),
                                   ("Red car score:", "LeaderText"), ("Last gen best:", "LastBestText"),
                                   ("Last gen average:", "LastAvgText"), ("Best ever:", "BestText")):
                    with dpg.table_row():
                        dpg.add_text(label)
                        dpg.add_text("-", tag=tag)
            with dpg.group(horizontal=True):
                dpg.add_button(label="Save best brain", callback=self.save)
                dpg.add_text("", tag="SaveText")

            with dpg.plot(label="Learning progress", height=190, width=-1):
                dpg.add_plot_legend()
                dpg.add_plot_axis(dpg.mvXAxis, label="generation", tag="GenAxis")
                with dpg.plot_axis(dpg.mvYAxis, label="score (m)", tag="ScoreAxis"):
                    dpg.add_line_series([], [], label="best", tag="BestSeries")
                    dpg.add_line_series([], [], label="average", tag="AvgSeries")

        with dpg.collapsing_header(label="Brain of the red car", default_open=True):
            dpg.add_text("", tag="DecisionText")
            dpg.add_drawlist(width=BRAIN_W, height=BRAIN_H, tag="BrainDraw")

    def save(self):
        self.trainer.save_best(self.save_path)
        dpg.set_value("SaveText", f"saved to {self.save_path}")

    def update_extra_panels(self):
        tr = self.trainer
        lead = tr.leader()
        dpg.set_value("GenText", str(tr.generation))
        dpg.set_value("AliveText", f"{int(tr.alive.sum())} / {tr.population}")
        dpg.set_value("LeaderText", f"{tr.fitness()[lead]:.0f} m   ({tr.v[lead] * 3.6:.0f} km/h)")
        if tr.history:
            _, best, avg, crashed = tr.history[-1]
            dpg.set_value("LastBestText", f"{best:.0f} m")
            dpg.set_value("LastAvgText", f"{avg:.0f} m  ({crashed:.0%} crashed)")
            dpg.set_value("BestText", f"{tr.best_fitness:.0f} m")
        if len(tr.history) != self.plotted:
            self.plotted = len(tr.history)
            gens = [h[0] for h in tr.history]
            dpg.set_value("BestSeries", [gens, [h[1] for h in tr.history]])
            dpg.set_value("AvgSeries", [gens, [h[2] for h in tr.history]])
            dpg.fit_axis_data("GenAxis")
            dpg.fit_axis_data("ScoreAxis")
        self.draw_brain(lead)

    def draw_brain(self, i):
        """Draw the leader's network: inputs -> hidden -> output, live."""
        tr = self.trainer
        dpg.delete_item("BrainDraw", children_only=True)
        x_in, y_in = tr.inputs[i], tr.hidden[i]
        W1, W2 = tr.brain.W1[i], tr.brain.W2[i]
        out = tr.outputs[i]

        n_in, n_h, n_o = len(x_in), len(y_in), len(out)
        top, bottom = 10, BRAIN_H - 10
        xi, xh, xo = 95, 190, 245
        yi = [top + k * (bottom - top) / (n_in - 1) for k in range(n_in)]
        yh = [top + 8 + k * (bottom - top - 16) / (n_h - 1) for k in range(n_h)]
        yo = [BRAIN_H * (o + 1) / (n_o + 1) for o in range(n_o)]

        def signal_color(value):
            a = int(min(255, abs(value) * 255))
            return (90, 170, 255, a) if value > 0 else (255, 90, 60, a)

        # Connections: brightness = how strongly the signal flows right now
        for h in range(n_h):
            for k in range(n_in):
                sig = W1[h, k] * x_in[k]
                if abs(sig) > 0.08:
                    dpg.draw_line((xi, yi[k]), (xh, yh[h]), color=signal_color(sig), thickness=1, parent="BrainDraw")
            for o in range(n_o):
                sig = W2[o, h] * y_in[h]
                dpg.draw_line((xh, yh[h]), (xo, yo[o]), color=signal_color(sig), thickness=2, parent="BrainDraw")

        # Neurons: filled by their activation
        def neuron(x, y, value, r):
            g = int(80 + 175 * min(1, abs(value)))
            fill = (g, g, g) if value >= 0 else (g, 80, 80)
            dpg.draw_circle((x, y), r, color=(20, 20, 20), fill=fill, parent="BrainDraw")

        for k in range(n_in):
            neuron(xi, yi[k], x_in[k], 4)
        for h in range(n_h):
            neuron(xh, yh[h], y_in[h], 5)
        for o, text in enumerate(["steer", "gas"]):
            neuron(xo, yo[o], out[o], 9)
            dpg.draw_text((xo + 12, yo[o] - 6), text, size=11, color=(220, 220, 220), parent="BrainDraw")

        # Input group labels
        groups = [("distance rays", 0, N_RAYS - 1), ("closing speed", N_RAYS, 2 * N_RAYS - 1)]
        for text, a, b in groups:
            dpg.draw_text((0, (yi[a] + yi[b]) / 2 - 6), text, size=12, color=(220, 220, 220), parent="BrainDraw")
            dpg.draw_line((84, yi[a]), (84, yi[b]), color=(160, 160, 160), parent="BrainDraw")
        for k, text in zip(range(2 * N_RAYS, n_in), ["own speed", "steering"]):
            dpg.draw_text((0, yi[k] - 6), text, size=11, color=(220, 220, 220), parent="BrainDraw")

        steer, pedal = out
        side = "right" if steer > 0 else "left"   # y points down: positive = clockwise
        pedal_text = f"GAS {pedal:.0%}" if pedal > 0 else f"BRAKE {-pedal:.0%}"
        dpg.set_value("DecisionText", f"Steer {side} {abs(steer):.0%}  |  {pedal_text}")
        dpg.configure_item("DecisionText", color=(0, 220, 0) if pedal > 0 else (255, 70, 70))

    # --------------------------------------------------------- drawing
    def draw_extra(self):
        tr = self.trainer
        lead = tr.leader()

        # Crash markers of this generation
        for (x, y), reason in tr.crashes:
            c = (255, 0, 0) if reason == "crashed" else (255, 160, 0)
            dpg.draw_line((x - 1, y - 1), (x + 1, y + 1), color=c, thickness=3, parent="Canvas")
            dpg.draw_line((x - 1, y + 1), (x + 1, y - 1), color=c, thickness=3, parent="Canvas")

        # Population as see-through ghosts
        for i in range(tr.population):
            if tr.alive[i] and i != lead:
                ghost = SimpleNamespace(l=CAR_LENGTH, a=tr.a[i], v=tr.v[i])
                draw_car(tr.fronts[i], tr.headings[i], ghost, "Canvas", color=AGENT_COLOR, alpha=90)
                if self.show_all_rays:
                    self.draw_rays(i, alpha_scale=0.35)

        # Leader: solid red with its sensor rays
        self.draw_rays(lead)
        leader = SimpleNamespace(l=CAR_LENGTH, a=tr.a[lead], v=tr.v[lead])
        draw_car(tr.fronts[lead], tr.headings[lead], leader, "Canvas", color=LEADER_COLOR)

    def draw_rays(self, i, alpha_scale=1.0):
        tr = self.trainer
        fx, fy = tr.fronts[i]
        for j, ang in enumerate(RAY_ANGLES):
            d = tr.dists[i, j]
            a = tr.headings[i] + ang
            end = (fx + math.cos(a) * d, fy + math.sin(a) * d)
            closeness = 1 - d / RAY_RANGE          # 0 = nothing seen, 1 = touching
            alpha = int((70 + 185 * closeness) * alpha_scale)
            dpg.draw_line((fx, fy), end, color=(255, 0, 0, alpha),
                          thickness=1 + 2 * closeness, parent="Canvas")
            if d < RAY_RANGE - 0.5:
                s = 0.35
                dpg.draw_quad((end[0] - s, end[1] - s), (end[0] + s, end[1] - s),
                              (end[0] + s, end[1] + s), (end[0] - s, end[1] + s),
                              color=(255, 0, 0, alpha), fill=(255, 0, 0, alpha), parent="Canvas")
