"""Interactive race-track simulator for trying out your own driving models.

Nothing runs until you press Start. Pick a model (any DrivingModel in the
models/ folder), build a track, and watch it learn iteration by iteration.
"""
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import dearpygui.dearpygui as dpg

from ..visualizer.window import Window
from ..visualizer.city_renderer import draw_car, GRASS
from .track import generate_track
from .env import RaceEnv, EnvConfig, RAY_ANGLES, RAY_RANGE, N_RAYS, CAR_LENGTH, CAR_WIDTH, AXLE_TO_FRONT
from .session import Session, load_models, ModelError, GHOST_EVERY
from .camera3d import GrillCamera, make_scenery, TRAFFIC_COLORS
from .start_grid import ground_marks, gantry_boxes, start_pose

PANEL_W = 380
CAM_W, CAM_H = 480, 290   # pixels of the AI camera view (top right)
ASPHALT = (70, 72, 76)
KERB_RED, KERB_WHITE = (200, 30, 30), (240, 240, 240)
WALL_TOP = (55, 57, 62)
AGENT_COLOR, LEADER_COLOR, GHOST_COLOR = (255, 140, 0), (220, 30, 30), (60, 140, 255)
TRAFFIC_COLOR = (150, 155, 165)
MAX_SKID_MARKS = 4000
FINISH_W, FINISH_H = 470, 360
AUTO_DELAY = 3.0      # s the finish screen stays up before auto-starting
LEADERBOARD_ROWS = 10
START_HOLD = 2.0      # s at the start of an iteration the followed car is kept (unless it crashes)
SWITCH_MARGIN = 2.0   # m another car must be ahead before the view switches to it
MEDALS = [(255, 215, 0), (200, 200, 210), (205, 127, 50)]


def fmt_time(t):
    """Seconds -> m:ss.s"""
    if t is None:
        return "-"
    return f"{int(t // 60)}:{t % 60:04.1f}"


class _EnvView:
    """Lets the base Window read time/frame from the current environment."""
    city = None
    ego = None
    segments = []
    vehicles = {}

    def __init__(self, win):
        self._win = win

    @property
    def t(self):
        return self._win.session.env.t

    @property
    def frame_count(self):
        return self._win.session.env.frame_count


class RaceWindow(Window):
    follow_label = "Follow the red car"

    def __init__(self, models_dir, saved_dir="saved"):
        self.models_dir = Path(models_dir)
        self.saved_dir = Path(saved_dir)
        self.models, self.load_errors = load_models(self.models_dir)
        if not self.models:
            raise SystemExit(f"No models found in {self.models_dir}")
        names = list(self.models)
        self.model_name = next((n for n in names if n.startswith("Neuroevolution")), names[0])

        self.track_cfg = dict(seed=1, width=12.0, curviness=0.45)
        self.env_cfg = EnvConfig()
        self.fast = False
        self.show_all_rays = False
        self.show_ghost = False
        self.show_line = True
        self.ghost_iteration = 1
        self.plotted = -1
        self.skid_count = 0
        self.last_iteration = None
        self.error = None
        self.auto_next = False        # start the next iteration by itself?
        self.countdown_end = None     # real time when the auto-start happens
        self.finish_shown_for = None  # iteration whose finish screen is showing
        self.lights_override = None   # start lights forced by a script (None = automatic)
        self.lights_were_on = False   # the light show ran: show "LIGHTS OUT" at the launch

        track = generate_track(**self.track_cfg)
        self.session = Session(self.models[self.model_name][0](), RaceEnv(track, self.env_cfg),
                               auto_continue=False)

        super().__init__(_EnvView(self))
        dpg.set_viewport_title("Autonomous driving simulator - bring your own model")
        dpg.add_draw_node(tag="SkidCanvas", parent="MainWindow", before="Canvas")
        dpg.add_draw_node(tag="HudCanvas", parent="MainWindow")   # on top, screen pixels
        self.create_finish_window()
        self.create_camera_window()
        # Clicking the track view or the panel must not cover the camera window
        for tag in ("MainWindow", "ControlsWindow"):
            dpg.configure_item(tag, no_bring_to_front_on_focus=True)
        dpg.set_item_label("RunStopButton", "Start")
        dpg.configure_item("PathsCheckbox", show=False)   # city-mode option, not used here
        self.draw_track()
        self.fit_view()

    # ------------------------------------------------------------ layout
    def setup(self):
        dpg.create_context()
        dpg.create_viewport(title="Simulator", width=1500, height=900)
        dpg.setup_dearpygui()

    def resize_windows(self):
        width, height = dpg.get_viewport_width(), dpg.get_viewport_height()
        dpg.set_item_width("ControlsWindow", PANEL_W)
        dpg.set_item_height("ControlsWindow", height - 38)
        dpg.set_item_pos("ControlsWindow", (0, 0))
        dpg.set_item_width("MainWindow", width - PANEL_W - 15)
        dpg.set_item_height("MainWindow", height - 38)
        dpg.set_item_pos("MainWindow", (PANEL_W, 0))
        if dpg.does_item_exist("CameraWindow"):
            dpg.set_item_pos("CameraWindow", (width - CAM_W - 40, 10))

    def create_camera_window(self):
        """Top right: the grill camera, the only thing the model gets to see."""
        self.camera = GrillCamera(CAM_W, CAM_H)
        with dpg.window(tag="CameraWindow", label="AI camera (grill) - the only thing the model sees",
                        no_collapse=True, no_close=True, no_resize=True, autosize=True, no_scrollbar=True):
            dpg.add_drawlist(width=CAM_W, height=CAM_H, tag="CameraDraw")
            dpg.add_text("", tag="CameraCaption", color=(180, 180, 180))
            dpg.add_checkbox(label="Show measurement dots", tag="CameraDots", default_value=False,
                             callback=lambda s, a: setattr(self.camera, "show_dots", a))
        self.resize_windows()

    def draw_camera(self):
        env = self.session.env
        if not env.n:
            return
        lead = self.followed()
        if self.fast:
            dpg.delete_item("CameraDraw", children_only=True)
            dpg.draw_text((CAM_W / 2 - 120, CAM_H / 2 - 10), "camera view paused in fast mode", size=16,
                          color=(200, 200, 200), parent="CameraDraw")
            return
        lit = self.start_lights()
        if lit:   # countdown: the view from pole position, looking at the start lights
            self.camera.render(env, lead, "CameraDraw", self.trees, pose=start_pose(env.track), lights=lit)
            dpg.set_value("CameraCaption", "On the grid: waiting for the lights to go out...")
            return
        self.camera.render(env, lead, "CameraDraw", self.trees)
        dpg.set_value("CameraCaption", f"Red car #{lead + 1}: height {self.camera.h:.1f} m, "
                                       f"{len(RAY_ANGLES)} depth columns, other AI cars are invisible ghosts")

    def toggle(self):
        super().toggle()
        dpg.set_item_label("RunStopButton", "Pause" if self.is_running else "Start")

    # ------------------------------------------------------------ hooks
    def has_follow_target(self):
        return True

    def followed(self):
        """The red car: the leading car, but without jumping around.

        - First START_HOLD seconds of an iteration: keep the same car (all cars
          start level, so the leader changes every frame), unless it crashes.
        - After that: switch only when another car is SWITCH_MARGIN metres ahead.
        - A car that is out (crashed, too slow, finished) hands over at once.
        """
        s, env = self.session, self.session.env
        best = s.leader()
        cur = getattr(self, "_followed", None)
        key = (s.iteration, id(env))
        restarted = key != getattr(self, "_followed_key", None) or env.t < getattr(self, "_followed_t", 0.0)
        self._followed_key, self._followed_t = key, env.t
        if restarted or cur is None or cur >= env.n or not env.alive[cur]:
            self._followed = best
        elif env.t >= START_HOLD and env.best_progress[best] > env.best_progress[cur] + SWITCH_MARGIN:
            self._followed = best
        return self._followed

    def follow_position(self):
        env = self.session.env
        return env.fronts[self.followed()] if env.n else None

    def step(self, n):
        try:
            if self.fast:
                end = time.perf_counter() + 0.05
                while time.perf_counter() < end and not self.session.waiting:
                    self.session.step()
            else:
                self.session.run(n)
        except ModelError as e:
            self.show_error(str(e))
        except Exception as e:  # simulator bug: still do not crash the window
            self.show_error(f"{type(e).__name__}: {e}")

    def show_error(self, text):
        self.error = text
        if self.is_running:
            self.stop()
            dpg.set_item_label("RunStopButton", "Start")
        dpg.set_value("ErrorText", text)
        dpg.configure_item("ErrorText", show=True)

    def clear_error(self):
        self.error = None
        dpg.configure_item("ErrorText", show=False)

    # ------------------------------------------------------------ panels
    def create_extra_panels(self):
        wrap = PANEL_W - 30
        with dpg.collapsing_header(label="Iterations", default_open=True):
            dpg.add_button(label="Start next iteration", tag="NextIterButton", width=-1,
                           callback=self.start_next_iteration, enabled=False)
            dpg.add_checkbox(label="Auto-start every next iteration", tag="AutoCheckbox",
                             callback=lambda s, a: self.set_auto(a))
            dpg.add_text("", tag="IterState", wrap=wrap, color=(190, 190, 190))

        with dpg.collapsing_header(label="Leaderboard (fastest car per iteration)", default_open=True):
            dpg.add_text("Nobody finished yet.", tag="LeaderboardEmpty", color=(190, 190, 190))
            with dpg.table(header_row=True, borders_innerH=True, tag="LeaderboardTable", show=False):
                for label in ("place", "iteration", "time", "behind #1"):
                    dpg.add_table_column(label=label)
                for r in range(LEADERBOARD_ROWS):
                    with dpg.table_row():
                        for c in range(4):
                            dpg.add_text("", tag=f"LB_{r}_{c}")

        with dpg.collapsing_header(label="Model", default_open=True):
            dpg.add_combo(list(self.models), default_value=self.model_name, tag="ModelCombo",
                          width=-1, callback=lambda s, a: self.select_model(a))
            dpg.add_text("", tag="ModelDescription", wrap=wrap, color=(190, 190, 190))
            with dpg.group(horizontal=True):
                dpg.add_button(label="Reset model (learn from zero)", callback=lambda: self.select_model(self.model_name))
                dpg.add_button(label="Reload models", callback=self.reload_models)
            with dpg.group(horizontal=True):
                dpg.add_input_text(tag="SavePath", default_value="", width=200, hint="file name")
                dpg.add_button(label="Save", callback=self.save_model)
                dpg.add_button(label="Load", callback=self.load_model)
            dpg.add_text("", tag="ModelStatus", wrap=wrap)
            dpg.add_text("", tag="ErrorText", wrap=wrap, color=(255, 90, 90), show=False)
            if self.load_errors:
                dpg.add_text("Could not load:\n" + "\n".join(self.load_errors), wrap=wrap, color=(255, 160, 60))

        with dpg.collapsing_header(label="Track", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_input_int(tag="SeedInput", label="seed", default_value=self.track_cfg["seed"], width=120)
                dpg.add_button(label="Random seed", callback=lambda: dpg.set_value("SeedInput", int(np.random.randint(0, 100000))))
            dpg.add_slider_float(tag="WidthSlider", label="road width (m)", min_value=8, max_value=20,
                                 default_value=self.track_cfg["width"], format="%.0f")
            dpg.add_slider_float(tag="CurvySlider", label="curviness", min_value=0.15, max_value=0.7,
                                 default_value=self.track_cfg["curviness"], format="%.2f")
            dpg.add_slider_int(tag="ObstacleSlider", label="obstacles", min_value=0, max_value=40,
                               default_value=self.env_cfg.n_obstacles)
            dpg.add_slider_int(tag="TrafficSlider", label="traffic cars", min_value=0, max_value=12,
                               default_value=self.env_cfg.n_traffic)
            dpg.add_slider_int(tag="TimeSlider", label="seconds / iteration", min_value=20, max_value=300,
                               default_value=int(self.env_cfg.max_time))
            dpg.add_button(label="Build track (model starts from zero)", callback=self.rebuild_track)
            dpg.add_text("", tag="TrackInfo", color=(190, 190, 190))

        with dpg.collapsing_header(label="Training", default_open=True):
            dpg.add_checkbox(label="Fast mode (draws less, trains faster)", tag="FastCheckbox",
                             callback=lambda: setattr(self, "fast", dpg.get_value("FastCheckbox")))
            dpg.add_checkbox(label="Show rays of all cars", tag="AllRaysCheckbox",
                             callback=lambda: setattr(self, "show_all_rays", dpg.get_value("AllRaysCheckbox")))
            with dpg.table(header_row=False):
                dpg.add_table_column()
                dpg.add_table_column()
                for label, tag in (("Iteration:", "IterText"), ("Cars driving:", "AliveText"),
                                   ("Red car:", "LeaderText"), ("Last iteration:", "LastText"),
                                   ("Furthest ever:", "BestText"), ("Record time:", "LapText"),
                                   ("Model says:", "ExtraText")):
                    with dpg.table_row():
                        dpg.add_text(label)
                        dpg.add_text("-", tag=tag, wrap=PANEL_W - 150)
            with dpg.plot(label="Distance covered per iteration (m)", height=180, width=-1):
                dpg.add_plot_legend()
                dpg.add_plot_axis(dpg.mvXAxis, label="iteration", tag="IterAxis")
                with dpg.plot_axis(dpg.mvYAxis, label="m", tag="ScoreAxis"):
                    dpg.add_line_series([], [], label="furthest car", tag="BestSeries")
                    dpg.add_line_series([], [], label="average car", tag="AvgSeries")
            with dpg.plot(label="Fastest finish per iteration (s, lower = better)", height=170, width=-1):
                dpg.add_plot_axis(dpg.mvXAxis, label="iteration", tag="TimeIterAxis")
                with dpg.plot_axis(dpg.mvYAxis, label="s", tag="TimeAxis"):
                    dpg.add_scatter_series([], [], label="fastest", tag="TimeSeries")
                    dpg.add_line_series([], [], label="record", tag="RecordSeries")

        with dpg.collapsing_header(label="Compare iterations (ghost replay)", default_open=True):
            dpg.add_checkbox(label="Show best car of iteration ... as blue ghost", tag="GhostCheckbox",
                             callback=lambda: setattr(self, "show_ghost", dpg.get_value("GhostCheckbox")))
            dpg.add_slider_int(tag="GhostSlider", label="iteration", min_value=1, max_value=1, default_value=1,
                               callback=lambda: setattr(self, "ghost_iteration", dpg.get_value("GhostSlider")))
            dpg.add_checkbox(label="Show its driving line", tag="LineCheckbox", default_value=True,
                             callback=lambda: setattr(self, "show_line", dpg.get_value("LineCheckbox")))
            dpg.add_text("", tag="GhostInfo", wrap=wrap, color=(120, 170, 255))

        with dpg.collapsing_header(label="Inside the red car's model", default_open=True):
            dpg.add_text("", tag="DecisionText")
            dpg.add_drawlist(width=PANEL_W - 30, height=330, tag="BrainDraw")

        with dpg.collapsing_header(label="View", default_open=False):
            dpg.add_button(label="Show whole track", callback=self.fit_view)

        self.update_model_text()

    # ------------------------------------------------- iterations / finish
    def create_finish_window(self):
        with dpg.window(tag="FinishWindow", label="Iteration finished", width=FINISH_W, height=FINISH_H,
                        show=False, no_collapse=True, no_close=True, no_resize=True):
            dpg.add_text("", tag="FinTitle", color=(255, 220, 80))
            dpg.add_separator()
            dpg.add_text("", tag="FinFastest", wrap=FINISH_W - 20)
            dpg.add_text("", tag="FinRecord", wrap=FINISH_W - 20)
            dpg.add_text("", tag="FinEnds", wrap=FINISH_W - 20, color=(190, 190, 190))
            dpg.add_separator()
            dpg.add_text("Top 5 cars of this iteration")
            with dpg.table(header_row=True, borders_innerH=True):
                for label in ("#", "car", "result", "time", "distance"):
                    dpg.add_table_column(label=label)
                for r in range(5):
                    with dpg.table_row():
                        for c in range(5):
                            dpg.add_text("", tag=f"Fin_{r}_{c}")
            dpg.add_separator()
            with dpg.group(horizontal=True):
                dpg.add_button(label="Start next iteration", tag="FinStart", width=200,
                               callback=self.start_next_iteration)
                dpg.add_checkbox(label="Auto-start", tag="FinAuto", callback=lambda s, a: self.set_auto(a))
            dpg.add_text("", tag="FinCountdown", color=(120, 200, 255))

    def show_finish(self, h):
        race = self.session.env.cfg.laps * self.session.env.track.length
        dpg.set_value("FinTitle", f"ITERATION {h['iteration']} FINISHED")
        if h["fastest"]:
            dpg.set_value("FinFastest", f"Fastest car: {fmt_time(h['fastest'])}   "
                                        f"({h['finished']} of {h['cars']} cars reached the finish)")
        else:
            dpg.set_value("FinFastest", f"Nobody reached the finish line. Furthest car: "
                                        f"{h['best_distance']:.0f} m ({h['best_distance'] / race:.0%} of the race)")
        prev = h["previous_record"]
        if h["new_record"] and prev is None:
            text, color = f"FIRST CAR OVER THE FINISH LINE! Record: {fmt_time(h['fastest'])}", (80, 255, 120)
        elif h["new_record"]:
            text = f"NEW RECORD! {fmt_time(h['fastest'])}  ({prev - h['fastest']:.1f} s faster than {fmt_time(prev)})"
            color = (80, 255, 120)
        elif prev is not None and h["fastest"]:
            text = (f"Record stays {fmt_time(self.session.record_time)} (iteration {self.session.record_iteration}); "
                    f"this time was {h['fastest'] - self.session.record_time:.1f} s slower")
            color = (230, 180, 90)
        elif self.session.record_time:
            text = f"Record: {fmt_time(self.session.record_time)} (iteration {self.session.record_iteration})"
            color = (230, 180, 90)
        else:
            text, color = "No record yet: the first car to finish sets it.", (190, 190, 190)
        dpg.set_value("FinRecord", text)
        dpg.configure_item("FinRecord", color=color)
        dpg.set_value("FinEnds", "How the cars ended:  " +
                      "   ".join(f"{k} {v}" for k, v in h["ends"].items()))
        for r in range(5):
            row = h["ranking"][r] if r < len(h["ranking"]) else None
            values = ("", "", "", "", "") if row is None else (
                str(r + 1), f"#{row['car'] + 1}", row["status"], fmt_time(row["time"]),
                f"{row['distance']:.0f} m")
            for c, v in enumerate(values):
                dpg.set_value(f"Fin_{r}_{c}", v)
        x = PANEL_W + (self.canvas_width - FINISH_W) / 2
        y = (self.canvas_height - FINISH_H) / 2
        dpg.set_item_pos("FinishWindow", (x, y))
        dpg.configure_item("FinishWindow", show=True)
        dpg.focus_item("FinishWindow")

    def hide_finish(self):
        dpg.configure_item("FinishWindow", show=False)
        self.countdown_end = None
        self.finish_shown_for = None

    def set_auto(self, value):
        self.auto_next = bool(value)
        dpg.set_value("AutoCheckbox", self.auto_next)
        dpg.set_value("FinAuto", self.auto_next)
        self.countdown_end = None

    def start_next_iteration(self):
        if not self.session.waiting:
            return
        self.hide_finish()
        try:
            self.session.start_iteration()
        except ModelError as e:
            self.show_error(str(e))
            return
        if not self.is_running:
            self.toggle()

    def handle_waiting(self):
        s = self.session
        dpg.configure_item("NextIterButton", enabled=s.waiting)
        if not s.waiting:
            dpg.set_value("IterState", f"Iteration {s.iteration} is driving." if self.is_running
                          else f"Iteration {s.iteration} paused.")
            return
        now = time.perf_counter()
        if self.finish_shown_for != s.iteration:
            self.finish_shown_for = s.iteration
            if not (self.fast and self.auto_next):
                self.show_finish(s.history[-1])
        if self.auto_next:
            if self.countdown_end is None:
                self.countdown_end = now + (0.0 if self.fast else AUTO_DELAY)
            if not self.is_running:
                self.countdown_end = now + AUTO_DELAY   # paused: hold the countdown
                msg = "Paused. Press Start to continue."
            elif now >= self.countdown_end:
                self.start_next_iteration()
                return
            else:
                msg = f"Next iteration starts in {math.ceil(self.countdown_end - now)} s..."
        else:
            msg = "Press 'Start next iteration' when you are ready."
        dpg.set_value("FinCountdown", msg)
        dpg.set_value("IterState", f"Iteration {s.iteration} finished. {msg}")

    def start_lights(self):
        """F1 start lights: how many of the 5 red lights are on (0 = off / lights out).
        They come on one by one during the countdown before an iteration starts.
        lights_override (set by a recording script) wins when it is not None."""
        if self.lights_override is not None:
            return self.lights_override
        s = self.session
        if not (s.waiting and self.auto_next and self.countdown_end and self.is_running) or self.fast:
            return 0
        left = self.countdown_end - time.perf_counter()
        return int(min(5, max(1, (AUTO_DELAY - left) / (AUTO_DELAY * 0.8 / 5) + 1)))

    def draw_start_lights(self, p, x, y):
        """Light board under the counter: during the countdown, and 'LIGHTS OUT' at the launch."""
        lit = self.start_lights()
        env = self.session.env
        speed = max(1, dpg.get_value("SpeedInput") or 1)      # about 1.2 s on screen at any speed
        launch = not lit and not self.session.waiting and env.t < 1.2 * speed and self.lights_were_on
        if lit:
            self.lights_were_on = True
        elif not launch:
            self.lights_were_on = False
            return
        w, h = 330, 74
        dpg.draw_rectangle((x, y), (x + w, y + h), color=(0, 0, 0, 0), fill=(10, 10, 12, 230), rounding=8, parent=p)
        for k in range(5):
            cx = x + 37 + k * 64
            for row in (0, 1):
                on = k < lit
                dpg.draw_circle((cx, y + 20 + row * 34), 13, color=(40, 40, 40),
                                fill=(255, 30, 30) if on else (55, 14, 14), parent=p)
        if launch:
            dpg.draw_text((x + w + 14, y + 16), "LIGHTS OUT!", size=34, color=(255, 255, 255), parent=p)

    def draw_hud(self):
        """Big counter on top of the track view (screen pixels)."""
        dpg.delete_item("HudCanvas", children_only=True)
        s, env, p = self.session, self.session.env, "HudCanvas"
        x, y, w = 12, 12, 430
        dpg.draw_rectangle((x, y), (x + w, y + 118), color=(0, 0, 0, 0), fill=(15, 15, 20, 200),
                           rounding=8, parent=p)
        title = f"ITERATION {s.iteration}"
        dpg.draw_text((x + 14, y + 6), title, size=32, color=(255, 255, 255), parent=p)
        if s.waiting:
            dpg.draw_text((x + 24 + 19 * len(title), y + 14), "FINISHED", size=22, color=(255, 220, 80), parent=p)
        dpg.draw_text((x + 14, y + 46), f"Race time  {fmt_time(env.t)}", size=20, color=(220, 220, 220), parent=p)
        rec = f"Record  {fmt_time(s.record_time)}" if s.record_time else "Record  -"
        dpg.draw_text((x + 230, y + 46), rec, size=20, color=(120, 255, 140), parent=p)

        # Progress bar: how far the red car is towards the finish line
        race = env.cfg.laps * env.track.length
        lead = self.followed()
        frac = min(env.best_progress[lead] / race, 1.0)
        bx0, by0, bx1, by1 = x + 14, y + 78, x + w - 14, y + 92
        dpg.draw_rectangle((bx0, by0), (bx1, by1), color=(90, 90, 90), fill=(50, 50, 55), parent=p)
        dpg.draw_rectangle((bx0, by0), (bx0 + (bx1 - bx0) * frac, by1), color=(0, 0, 0, 0),
                           fill=(220, 40, 40), parent=p)
        if s.history:  # where the furthest car of the previous iteration got
            prev = min(s.history[-1]["best_distance"] / race, 1.0)
            px = bx0 + (bx1 - bx0) * prev
            dpg.draw_line((px, by0 - 4), (px, by1 + 4), color=(255, 255, 255), thickness=2, parent=p)
        dpg.draw_text((x + 14, y + 96), f"Red car {frac:.0%}  |  {int(env.alive.sum())}/{env.n} cars driving"
                                        f"  |  white line = last iteration",
                      size=13, color=(200, 200, 200), parent=p)

        # Which car the camera follows, next to the counter
        sx, sw = x + w + 12, 250
        dpg.draw_rectangle((sx, y), (sx + sw, y + 70), color=(0, 0, 0, 0), fill=(15, 15, 20, 200),
                           rounding=8, parent=p)
        dpg.draw_rectangle((sx, y), (sx + 8, y + 70), color=(0, 0, 0, 0), fill=LEADER_COLOR, rounding=4, parent=p)
        dpg.draw_text((sx + 20, y + 6), "SPECTATING", size=15, color=(190, 190, 190), parent=p)
        dpg.draw_text((sx + 20, y + 24), f"CAR #{lead + 1}", size=32, color=(255, 255, 255), parent=p)
        state = env.status[lead]
        if state != "driving":
            dpg.draw_text((sx + 140, y + 34), state.upper(), size=15,
                          color=(120, 255, 140) if state == "finished" else (255, 110, 90), parent=p)
        self.draw_start_lights(p, x, y + 130)

    # ------------------------------------------------------------ actions
    def update_model_text(self):
        cls, path = self.models[self.model_name]
        dpg.set_value("ModelDescription", cls.description or "(no description)")
        dpg.set_value("SavePath", f"{path.stem}")

    def select_model(self, name):
        self.model_name = name
        dpg.set_value("ModelCombo", name)
        self.clear_error()
        try:
            self.session.set_model(self.models[name][0]())
            dpg.set_value("ModelStatus", "Fresh model: learning starts from zero.")
        except ModelError as e:
            self.show_error(str(e))
        self.after_reset()
        self.update_model_text()

    def reload_models(self):
        self.models, self.load_errors = load_models(self.models_dir)
        dpg.configure_item("ModelCombo", items=list(self.models))
        if self.model_name not in self.models:
            self.model_name = list(self.models)[0]
            dpg.set_value("ModelCombo", self.model_name)
        msg = f"Found {len(self.models)} models."
        if self.load_errors:
            msg += "\nCould not load:\n" + "\n".join(self.load_errors)
        dpg.set_value("ModelStatus", msg)
        self.select_model(self.model_name)

    def save_model(self):
        self.saved_dir.mkdir(exist_ok=True)
        path = self.saved_dir / (dpg.get_value("SavePath") or "model")
        try:
            self.session.model.save(str(path))
            dpg.set_value("ModelStatus", f"Saved to {path}.*")
        except Exception as e:
            dpg.set_value("ModelStatus", f"Save failed: {e}")

    def load_model(self):
        path = self.saved_dir / (dpg.get_value("SavePath") or "model")
        try:
            self.session.model.load(str(path))
            self.session.start_iteration(next_number=False)
            dpg.set_value("ModelStatus", f"Loaded {path}.*")
        except Exception as e:
            dpg.set_value("ModelStatus", f"Load failed: {e}")

    def rebuild_track(self):
        self.track_cfg = dict(seed=dpg.get_value("SeedInput"), width=dpg.get_value("WidthSlider"),
                              curviness=dpg.get_value("CurvySlider"))
        self.env_cfg = EnvConfig(n_obstacles=dpg.get_value("ObstacleSlider"),
                                 n_traffic=dpg.get_value("TrafficSlider"),
                                 max_time=float(dpg.get_value("TimeSlider")),
                                 seed=self.track_cfg["seed"])
        try:
            track = generate_track(**self.track_cfg)
        except RuntimeError as e:
            dpg.set_value("TrackInfo", str(e))
            return
        # New track = new start: a fresh model that has learned nothing yet
        self.session.env = RaceEnv(track, self.env_cfg)
        self.draw_track()
        self.select_model(self.model_name)
        dpg.set_value("ModelStatus", "New track: the model forgot everything and learns from zero.")

    def after_reset(self):
        self.plotted = -1
        self.clear_skids()
        self.hide_finish()

    def fit_view(self):
        x0, y0, x1, y1 = self.session.env.track.bounds
        w, h = self.canvas_width, self.canvas_height
        self.zoom = 0.92 * min(w / (x1 - x0 + 20), h / (y1 - y0 + 20))
        self.offset = (-(x0 + x1) / 2, -(y0 + y1) / 2)
        self.follow_ego = False
        dpg.set_value("FollowCheckbox", False)

    # ------------------------------------------------------------ drawing
    def draw_track(self):
        dpg.delete_item("MapCanvas", children_only=True)
        tr = self.session.env.track
        L, R, n, parent = tr.left, tr.right, tr.n, "MapCanvas"
        nrm = tr.normal

        def quad(a, b, c, d, color):
            dpg.draw_quad(a, b, c, d, color=color, fill=color, thickness=1, parent=parent)

        # Trees on the grass (the same ones the 3D camera shows)
        self.trees = make_scenery(tr, tr.seed)
        ring = np.stack([np.cos(np.linspace(0, 2 * np.pi, 13)), np.sin(np.linspace(0, 2 * np.pi, 13))], axis=1)

        def disc(cx, cy, r, fill):   # circles in world metres (draw_circle radius would not zoom)
            dpg.draw_polygon((ring * r + (cx, cy)).tolist(), color=fill, fill=fill, thickness=0, parent=parent)

        for x, y, height, radius in self.trees:
            disc(x + 1.2, y + 1.2, radius, (0, 0, 0, 50))
            disc(x, y, radius, (45, 100, 50))
            disc(x - radius * 0.25, y - radius * 0.25, radius * 0.55, (60, 125, 62))
        # Asphalt, kerbs on the inside of the edges (red/white), 1 m walls on the edges
        step = 2
        for i in range(0, n, step):
            j = (i + step) % n
            quad(L[i], L[j], R[j], R[i], ASPHALT)
        for i in range(0, n, 2):
            j = (i + 2) % n
            c = KERB_RED if (i // 4) % 2 else KERB_WHITE
            quad(L[i], L[j], L[j] + nrm[j] * 1.0, L[i] + nrm[i] * 1.0, c)
            quad(R[i] - nrm[i] * 1.0, R[j] - nrm[j] * 1.0, R[j], R[i], c)
        for i in range(0, n, 2):
            j = (i + 2) % n
            for side, edge in ((-1, L), (1, R)):   # thin dark wall just outside the edge
                a0, b0 = edge[i], edge[j]
                quad(a0, b0, b0 + side * nrm[j] * 0.4, a0 + side * nrm[i] * 0.4, WALL_TOP)
        # Start / finish straight: chequered line, F1 grid boxes behind it, and the
        # start-light gantry over the track (seen from above: its beam and posts)
        for q, col in ground_marks(tr):
            quad(*q, col)
        for foot, z0, z1, col in gantry_boxes(tr):
            dpg.draw_quad(*foot, color=(25, 25, 30, 220), fill=(*col, 200), thickness=1, parent=parent)
        # Obstacles
        env = self.session.env
        for box, kind in zip(env.obstacles, env.obstacle_kinds):
            color = (255, 120, 0) if kind == "cone" else (230, 230, 60)
            dpg.draw_quad(*box, color=(30, 30, 30), fill=color, thickness=1, parent=parent)
        dpg.set_value("TrackInfo", f"Track length {tr.length:.0f} m, width {tr.width:.0f} m")

    def clear_skids(self):
        dpg.delete_item("SkidCanvas", children_only=True)
        self.skid_count = 0

    def draw_skids(self):
        env = self.session.env
        if self.skid_count > MAX_SKID_MARKS:
            return
        for i in np.flatnonzero(env.sliding):
            h = env.headings[i]
            fwd = np.array([math.cos(h), math.sin(h)])
            right = np.array([-fwd[1], fwd[0]])
            rear = env.fronts[i] - fwd * AXLE_TO_FRONT
            for side in (-0.75, 0.75):
                p = rear + right * side
                s = 0.25
                dpg.draw_quad(p - fwd * s - right * 0.12, p + fwd * s - right * 0.12,
                              p + fwd * s + right * 0.12, p - fwd * s + right * 0.12,
                              color=(25, 25, 25, 120), fill=(25, 25, 25, 120), thickness=0, parent="SkidCanvas")
                self.skid_count += 1

    def draw_dynamic(self):
        s, env = self.session, self.session.env
        if s.iteration != self.last_iteration:
            self.last_iteration = s.iteration
            self.clear_skids()

        # Ghost replay of an earlier iteration
        if self.show_ghost and self.ghost_iteration in s.ghosts:
            frames = s.ghosts[self.ghost_iteration]
            if self.show_line:
                pts = frames[::3, :2].tolist()
                if len(pts) > 1:
                    dpg.draw_polyline(pts, color=(*GHOST_COLOR, 200), thickness=2, parent="Canvas")
            k = min(int(env.frame_count / GHOST_EVERY), len(frames) - 1)
            x, y, h = frames[k]
            ghost = SimpleNamespace(l=CAR_LENGTH, a=0, v=1)
            draw_car((x, y), h, ghost, "Canvas", color=GHOST_COLOR, alpha=170)

        # Traffic
        fronts, heads = env.traffic.poses()
        for k, (front, heading) in enumerate(zip(fronts, heads)):
            car = SimpleNamespace(l=CAR_LENGTH, a=0.0, v=env.traffic.v[k])
            draw_car(front, heading, car, "Canvas", color=TRAFFIC_COLORS[k % len(TRAFFIC_COLORS)])

        # Crash markers
        for (x, y), reason in env.crashes:
            dpg.draw_line((x - 1.2, y - 1.2), (x + 1.2, y + 1.2), color=(255, 0, 0), thickness=3, parent="Canvas")
            dpg.draw_line((x - 1.2, y + 1.2), (x + 1.2, y - 1.2), color=(255, 0, 0), thickness=3, parent="Canvas")

        if not self.fast:
            self.draw_skids()

        lead = self.followed()
        for i in range(env.n):
            if env.alive[i] and i != lead:
                car = SimpleNamespace(l=CAR_LENGTH, a=env.a[i], v=env.v[i])
                draw_car(env.fronts[i], env.headings[i], car, "Canvas", color=AGENT_COLOR, alpha=90)
                if self.show_all_rays:
                    self.draw_rays(i, 0.35)
        self.draw_fov(lead)
        self.draw_rays(lead)
        car = SimpleNamespace(l=CAR_LENGTH, a=env.a[lead], v=env.v[lead])
        draw_car(env.fronts[lead], env.headings[lead], car, "Canvas", color=LEADER_COLOR,
                 steer=env.steer[lead], stripe=True)

    def draw_fov(self, i):
        """Shaded wedge: the part of the world the grill camera of car i can see."""
        env = self.session.env
        fx, fy = env.fronts[i]
        pts = []
        for j, ang in enumerate(RAY_ANGLES):
            a = env.headings[i] + ang
            d = env.dists[i, j]
            pts.append((fx + math.cos(a) * d, fy + math.sin(a) * d))
        for p, q in zip(pts[:-1], pts[1:]):
            dpg.draw_triangle((fx, fy), p, q, color=(0, 0, 0, 0), fill=(255, 230, 120, 45), parent="Canvas")

    def draw_rays(self, i, alpha_scale=1.0):
        env = self.session.env
        fx, fy = env.fronts[i]
        for j, ang in enumerate(RAY_ANGLES):
            d = env.dists[i, j]
            a = env.headings[i] + ang
            end = (fx + math.cos(a) * d, fy + math.sin(a) * d)
            closeness = 1 - d / RAY_RANGE
            alpha = int((60 + 195 * closeness ** 2) * alpha_scale)
            dpg.draw_line((fx, fy), end, color=(255, 0, 0, alpha), thickness=1 + 2 * closeness, parent="Canvas")
            if d < RAY_RANGE - 0.5:
                q = 0.4
                dpg.draw_quad((end[0] - q, end[1] - q), (end[0] + q, end[1] - q), (end[0] + q, end[1] + q),
                              (end[0] - q, end[1] + q), color=(255, 0, 0, alpha), fill=(255, 0, 0, alpha),
                              parent="Canvas")

    def render_loop(self):
        self.update_inertial_zoom()
        if self.follow_ego:
            pos = self.follow_position()
            if pos is not None:
                self.offset = (-float(pos[0]), -float(pos[1]))
        self.update_offset_zoom_slider()

        dpg.delete_item("OverlayCanvas", children_only=True)
        dpg.delete_item("Canvas", children_only=True)
        self.draw_bg(color=GRASS)
        self.draw_dynamic()

        self.apply_transformation()
        dpg.apply_transform("SkidCanvas", self._transform())
        self.draw_hud()
        self.draw_camera()
        self.update_panels()
        self.handle_waiting()

        if self.is_running:
            self.step(self.speed)

    def _transform(self):
        screen_center = dpg.create_translation_matrix([self.canvas_width / 2, self.canvas_height / 2, -0.01])
        translate = dpg.create_translation_matrix(self.offset)
        scale = dpg.create_scale_matrix([self.zoom, self.zoom])
        return screen_center * scale * translate

    # ------------------------------------------------------------ panels
    def update_extra_panels(self):
        s, env = self.session, self.session.env
        lead = self.followed()
        L = env.track.length
        dpg.set_value("IterText", str(s.iteration))
        dpg.set_value("AliveText", f"{int(env.alive.sum())} / {env.n}")
        if env.status[lead] == "finished":
            dpg.set_value("LeaderText", f"finished in {fmt_time(env.finish_time[lead])}")
        else:
            lap = min(len(env.lap_times[lead]) + 1, env.cfg.laps)
            dpg.set_value("LeaderText", f"{env.best_progress[lead]:.0f} m, lap {lap}, {env.v[lead] * 3.6:.0f} km/h")
        if s.history:
            h = s.history[-1]
            fastest = f", fastest {fmt_time(h['fastest'])}" if h["fastest"] else ""
            dpg.set_value("LastText", f"furthest {h['best_distance']:.0f} m{fastest}, "
                                      f"{h['finished']} finished, {h['crashed']:.0%} crashed")
            furthest = max(x["best_distance"] for x in s.history)
            dpg.set_value("BestText", f"{furthest:.0f} m ({min(furthest / L, env.cfg.laps):.0%} of the race)")
            dpg.set_value("LapText", f"{fmt_time(s.record_time)} (iteration {s.record_iteration})"
                          if s.record_time else "nobody finished yet")
            extra = h.get("extra") or {}
            dpg.set_value("ExtraText", ", ".join(f"{k}: {v:.3g}" if isinstance(v, (int, float)) else f"{k}: {v}"
                                                 for k, v in extra.items()) or "-")
        if len(s.history) != self.plotted:
            self.plotted = len(s.history)
            its = [h["iteration"] for h in s.history]
            dpg.set_value("BestSeries", [its, [h["best_distance"] for h in s.history]])
            dpg.set_value("AvgSeries", [its, [h["avg_distance"] for h in s.history]])
            done = [h for h in s.history if h["fastest"]]
            dpg.set_value("TimeSeries", [[h["iteration"] for h in done], [h["fastest"] for h in done]])
            rec_x, rec_y, best = [], [], None
            for h in done:
                best = h["fastest"] if best is None else min(best, h["fastest"])
                rec_x.append(h["iteration"]); rec_y.append(best)
            dpg.set_value("RecordSeries", [rec_x, rec_y])
            self.update_leaderboard(done)
            for axis in ("IterAxis", "ScoreAxis", "TimeIterAxis", "TimeAxis"):
                dpg.fit_axis_data(axis)
            if s.ghosts:
                dpg.configure_item("GhostSlider", min_value=min(s.ghosts), max_value=max(s.ghosts))
        hist = {h["iteration"]: h for h in s.history}
        g = hist.get(self.ghost_iteration)
        if g and self.ghost_iteration in s.ghosts:
            result = f"finished in {fmt_time(g['fastest'])}" if g["fastest"] else f"got {g['best_distance']:.0f} m"
            dpg.set_value("GhostInfo", f"Iteration {g['iteration']}: best car {result}")
        else:
            dpg.set_value("GhostInfo", "Finish at least one iteration on this track to replay it.")
        self.draw_brain(lead)

    def update_leaderboard(self, done):
        """Iterations ranked by the time of their fastest car (one entry per iteration)."""
        ranked = sorted(done, key=lambda h: h["fastest"])[:LEADERBOARD_ROWS]
        dpg.configure_item("LeaderboardEmpty", show=not ranked)
        dpg.configure_item("LeaderboardTable", show=bool(ranked))
        latest = self.session.history[-1]["iteration"] if self.session.history else None
        for r in range(LEADERBOARD_ROWS):
            if r < len(ranked):
                h = ranked[r]
                gap = "-" if r == 0 else f"+{h['fastest'] - ranked[0]['fastest']:.1f} s"
                new = "  NEW" if h["iteration"] == latest else ""   # the iteration that just finished
                values = (f"{r + 1}.", f"{h['iteration']}{new}", fmt_time(h["fastest"]), gap)
                color = MEDALS[r] if r < 3 else (220, 220, 220)
            else:
                values, color = ("", "", "", ""), (220, 220, 220)
            for c, v in enumerate(values):
                dpg.set_value(f"LB_{r}_{c}", v)
                dpg.configure_item(f"LB_{r}_{c}", color=color)

    def draw_brain(self, i):
        dpg.delete_item("BrainDraw", children_only=True)
        env = self.session.env
        try:
            info = self.session.model.inspect(i)
        except Exception as e:
            info = None
            dpg.set_value("DecisionText", f"inspect() failed: {e}")
        steer, pedal = (env.steer[i] / math.radians(env.cfg.max_steer_deg), env.a[i])
        side = "right" if steer > 0 else "left"
        ptxt = f"GAS {env.a[i] / env.cfg.max_accel:.0%}" if pedal > 0 else f"BRAKE {-env.a[i] / env.cfg.max_brake:.0%}"
        slide = "   SLIDING!" if env.sliding[i] else ""
        dpg.set_value("DecisionText", f"Wheel {side} {abs(steer):.0%}  |  {ptxt}{slide}")
        dpg.configure_item("DecisionText", color=(0, 220, 0) if pedal > 0 else (255, 80, 80))
        if not info:
            dpg.draw_text((10, 10), "This model does not show its inside\n(implement inspect() to see it here).",
                          size=13, color=(170, 170, 170), parent="BrainDraw")
            return

        acts = [np.asarray(a, dtype=float).ravel() for a in info["activations"]]
        weights = [np.asarray(w, dtype=float) for w in info.get("weights", [])]
        W, H = PANEL_W - 30, 330
        x_cols = np.linspace(100, W - 40, len(acts))
        ys = []
        for a in acts:
            n = len(a)
            top, bottom = (10, H - 10) if n > 1 else (H / 2, H / 2)
            ys.append(np.linspace(top, bottom, n) if n > 1 else np.array([H / 2]))

        def color(v):
            alpha = int(min(255, abs(v) * 255))
            return (90, 170, 255, alpha) if v > 0 else (255, 90, 60, alpha)

        for k, Wk in enumerate(weights):
            if k + 1 >= len(acts) or Wk.shape != (len(acts[k + 1]), len(acts[k])):
                continue
            sig = Wk * acts[k][None, :]
            thick = 2 if k == len(weights) - 1 else 1
            for o in range(sig.shape[0]):
                for j in range(sig.shape[1]):
                    if abs(sig[o, j]) > 0.08:
                        dpg.draw_line((x_cols[k], ys[k][j]), (x_cols[k + 1], ys[k + 1][o]),
                                      color=color(sig[o, j]), thickness=thick, parent="BrainDraw")
        for k, a in enumerate(acts):
            r = 4 if len(a) > 20 else 5 if k < len(acts) - 1 else 9
            for j, v in enumerate(a):
                g = int(80 + 175 * min(1, abs(v)))
                fill = (g, g, g) if v >= 0 else (g, 80, 80)
                dpg.draw_circle((x_cols[k], ys[k][j]), r, color=(20, 20, 20), fill=fill, parent="BrainDraw")
        # Labels: input groups and output names
        if len(acts[0]) == env.n_obs:
            y0 = ys[0]
            for text, a, b in (("camera depth", 0, N_RAYS - 1), ("closing speed", N_RAYS, 2 * N_RAYS - 1)):
                dpg.draw_text((0, (y0[a] + y0[b]) / 2 - 7), text, size=13, color=(220, 220, 220), parent="BrainDraw")
                dpg.draw_line((88, y0[a]), (88, y0[b]), color=(160, 160, 160), parent="BrainDraw")
            for k, text in ((2 * N_RAYS, "own speed"), (2 * N_RAYS + 1, "steering")):
                dpg.draw_text((0, y0[k] - 7), text, size=12, color=(220, 220, 220), parent="BrainDraw")
        if len(acts[-1]) == 2:
            for j, text in enumerate(("steer", "pedal")):
                dpg.draw_text((x_cols[-1] + 12, ys[-1][j] - 7), text, size=12, color=(220, 220, 220), parent="BrainDraw")
