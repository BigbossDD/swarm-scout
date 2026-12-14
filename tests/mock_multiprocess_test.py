"""Smoke-test run_swarm.py against mock CARLA with any options (MP_ARGS), e.g.
    MP_ARGS="--multiprocess" python tests/mock_multiprocess_test.py        (needs an MQTT broker on :1883)
    MP_ARGS="--bus local --headless --kill tracker+20" python tests/mock_multiprocess_test.py
    KILL_TARGET=600 MP_ARGS="--bus local --headless" python tests/mock_multiprocess_test.py   (ABORTED path)"""

import math
import random
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "sim"))
from agents.geometry import ground_to_pixel  # noqa: E402

import os  # noqa: E402
KILL_AT = int(os.environ.get("KILL_TARGET", "0"))
_FRAME = [0]
rng = random.Random(3)
W, H = 640, 480

# ------------------------------------------------------------------ fake carla
carla = types.ModuleType("carla")
class Location:
    def __init__(self, x=0.0, y=0.0, z=0.0): self.x, self.y, self.z = x, y, z
class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0): self.pitch, self.yaw = pitch, yaw
class Transform:
    def __init__(self, location=None, rotation=None): self.location, self.rotation = location or Location(), rotation or Rotation()
class Img:
    def __init__(self, frame, idx):
        a = np.zeros((H, W, 4), np.uint8); a[0, 0, 0] = idx
        self.raw_data, self.frame, self.height, self.width = a.tobytes(), frame, H, W
CAMS = []
class Cam:
    def __init__(self, tf): self.tf, self.cb, self.idx = tf, None, len(CAMS); CAMS.append(self)
    def listen(self, cb): self.cb = cb
    def set_transform(self, tf): self.tf = tf
    def stop(self): pass
    def destroy(self): pass
class BP:
    def set_attribute(self, *a): pass
    def has_attribute(self, n): return True
class Lib:
    def find(self, name): return BP()
class Settings:
    synchronous_mode, fixed_delta_seconds = False, None
class _J:
    def __init__(self, i, x, y): self.id = i; self.bounding_box = types.SimpleNamespace(location=Location(x, y, 0))
class _WP:
    def __init__(self, j): self.is_junction = True; self._j = j
    def get_junction(self): return self._j
class Map:
    name = "Carla/Maps/MockTown"
    def generate_waypoints(self, d):
        return [_WP(_J(i * 10 + k, x, y)) for i, x in enumerate(range(-100, 101, 50)) for k, y in enumerate(range(-80, 81, 40))]
    def get_spawn_points(self):
        return [Transform(Location(x, y, 0.5)) for x in range(-100, 101, 25) for y in range(-80, 81, 20)]
class Car:
    def __init__(self, kind):
        self.id = rng.randint(1, 9999); self.kind = kind; self.x, self.y = rng.uniform(-100, 100), rng.uniform(-80, 80)
        self.h = rng.uniform(0, 6.28); self.v = rng.uniform(5, 9)
    def step(self, dt):
        self.x += self.v * math.cos(self.h) * dt; self.y += self.v * math.sin(self.h) * dt
        if abs(self.x) > 100: self.h = math.pi - self.h
        if abs(self.y) > 80: self.h = -self.h
    def get_location(self):
        if self.kind == "target" and KILL_AT and _FRAME[0] >= KILL_AT:
            raise RuntimeError("actor destroyed")            # KILL_TARGET=<frame>: simulator removes the car
        return Location(self.x, self.y, 0.0)
    def set_transform(self, tf): self.x, self.y = tf.location.x, tf.location.y
CARS = [Car("target")] + [Car("decoy") for _ in range(25)]
CARS[0].type_id = "vehicle.toyota.prius"
class World:
    frame = 0
    def get_settings(self): return Settings()
    def set_weather(self, w): self.weather = w
    def apply_settings(self, s): pass
    def get_map(self): return Map()
    def get_blueprint_library(self): return Lib()
    def spawn_actor(self, bp, tf): return Cam(tf)
    def try_spawn_actor(self, bp, tf):
        c = Car("twin"); c.set_autopilot = lambda *a: None; CARS.append(c); return c
    def get_actors(self, ids):
        s = set(ids); return [c for c in CARS if c.id in s]
    def tick(self):
        self.frame += 1; _FRAME[0] = self.frame
        for c in CARS: c.step(0.05)
        for cam in CAMS:
            cam.cb(Img(self.frame, cam.idx))
        return self.frame
class TM:
    def set_synchronous_mode(self, v): pass
    def set_random_device_seed(self, s): pass
    def get_port(self): return 8000
class Client:
    def __init__(self, *a): self.w = World()
    def set_timeout(self, t): pass
    def get_world(self): return self.w
    def get_trafficmanager(self, p): return TM()
    def apply_batch_sync(self, b, s=False): return []
class WeatherParameters:
    def __init__(self, **k):
        for f in ("cloudiness", "precipitation", "sun_altitude_angle", "wetness"): setattr(self, f, k.get(f, 0.0))
WeatherParameters.ClearNoon = WeatherParameters(sun_altitude_angle=60)
WeatherParameters.HardRainSunset = WeatherParameters(cloudiness=100, precipitation=100, sun_altitude_angle=10, wetness=100)
carla.WeatherParameters = WeatherParameters
carla.Location, carla.Rotation, carla.Transform, carla.Client = Location, Rotation, Transform, Client
carla.command = types.SimpleNamespace(DestroyActor=lambda i: i)
sys.modules["carla"] = carla

# ------------------------------------------------------------------ fake drone_live
dl = types.ModuleType("drone_live")
dl.ART, dl.CHEN_RGB = ROOT, {"white": (235, 235, 235), "red": (180, 25, 25)}
class Perception:
    def __init__(self, *a, **k): pass
    def __call__(self, frame):
        cam = CAMS[int(frame[0, 0, 0])]
        pose = (cam.tf.location.x, cam.tf.location.y, cam.tf.location.z, cam.tf.rotation.yaw, cam.tf.rotation.pitch)
        out = []
        for c in CARS:
            uv = ground_to_pixel(c.x, c.y, pose, W, H, 90.0, 0.0)
            if uv is None or not (0 <= uv[0] < W and 0 <= uv[1] < H): continue
            p = 0.95 if c.kind in ("target", "twin") else 0.05
            out.append({"box": (int(uv[0]) - 8, int(uv[1]) - 4, int(uv[0]) + 8, int(uv[1]) + 4), "cls": "car",
                        "det_conf": 0.9, "make": {"toyota": p}, "color": {"white": p}, "type": {"car": 1.0}})
        return out
dl.Perception = Perception
dl.spawn_world = lambda client, world, tm, args: (CARS[0], [c.id for c in CARS[1:]])
sys.modules["drone_live"] = dl

if __name__ == "__main__":
    import cv2  # noqa: E402
    SHOTS = []
    cv2.imshow = lambda name, img: SHOTS.append(img.copy())
    _kc = [0]
    def _wk(d=0):
        _kc[0] += 1
        return {300: ord("v"), 700: ord("v"), 900: ord("2"), 1100: ord("a")}.get(_kc[0], -1)
    cv2.waitKey = _wk
    cv2.destroyAllWindows = lambda: None
    import run_swarm  # noqa: E402
    import os
    extra = os.environ.get("MP_ARGS", "").split()
    sys.argv = ["run_swarm.py", "--show-gt", "--record"] + extra + [ "--duration", "400", "--deadline", "300",
                "--weather-at", "40", "--shoot-rate", "0.05", "--dropout-rate", "2", "--district-margin", "0", "--duration", "260", "--out", str(ROOT / "tests" / "_mock_mp_out")]
    run_swarm.main()

    if not SHOTS:
        sys.exit(0)
    cv2.imwrite(str(ROOT / "tests" / "_mock_out" / "screen.jpg"), SHOTS[-1])
    for k in (200, 400, 480):
        if k < len(SHOTS): cv2.imwrite(str(ROOT / "tests" / "_mock_out" / f"view_{k}.jpg"), SHOTS[k])
    cv2.imwrite(str(ROOT / "tests" / "_mock_out" / "screen_mid.jpg"), SHOTS[len(SHOTS) // 3])
    print("screens", len(SHOTS), SHOTS[-1].shape)
