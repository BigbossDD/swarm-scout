"""Everything that talks to CARLA directly: connection, synchronous mode, actors, weather, cameras."""
import queue
import random

import carla
import numpy as np

WEATHER_FIELDS = ("cloudiness", "precipitation", "precipitation_deposits", "wind_intensity", "sun_azimuth_angle",
                  "sun_altitude_angle", "fog_density", "fog_distance", "wetness")


class Sim:
    """CARLA client in synchronous mode. Restores the server's settings on close()."""
    def __init__(self, dt, seed, host="localhost", port=2000, tm_port=8000):
        self.client = carla.Client(host, port)
        self.client.set_timeout(30.0)
        self.world = self.client.get_world()
        self.tm = self.client.get_trafficmanager(tm_port)
        self._old = self.world.get_settings()
        s = self.world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, dt
        self.world.apply_settings(s)
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(seed)
        self.map = self.world.get_map()
        self.lib = self.world.get_blueprint_library()

    def spawn_points(self):
        return self.map.get_spawn_points()

    def tick(self):
        return self.world.tick()

    def destroy(self, actor_ids):
        self.client.apply_batch_sync([carla.command.DestroyActor(i) for i in actor_ids], True)

    def close(self):
        self.tm.set_synchronous_mode(False)
        self.world.apply_settings(self._old)


# ----------------------------------------------------------------------------- actors
def make_plate(rng):
    return f"{rng.randint(10, 99)}-{rng.randint(10000, 99999)}"


def spawn_twins(world, tm, target, n, color_rgb):
    """n cars of the target's model and colour (decoys), on autopilot."""
    lib = world.get_blueprint_library()
    sps = world.get_map().get_spawn_points()
    random.shuffle(sps)
    out = []
    for sp in sps:
        if len(out) >= n:
            break
        bp = lib.find(target.type_id)
        if bp.has_attribute("color"):
            bp.set_attribute("color", ",".join(map(str, color_rgb)))
        a = world.try_spawn_actor(bp, sp)
        if a:
            a.set_autopilot(True, tm.get_port())
            out.append(a)
    return out


def junction_centers(world):
    centers = {}
    for wp in world.get_map().generate_waypoints(6.0):
        if wp.is_junction:
            j = wp.get_junction()
            if j.id not in centers:
                loc = j.bounding_box.location
                centers[j.id] = (float(loc.x), float(loc.y))
    return list(centers.values())


def actor_xy(actor):
    """(x, y) of an actor, or None if the simulator has removed it."""
    try:
        loc = actor.get_location()
        return (loc.x, loc.y)
    except RuntimeError:
        return None


# ----------------------------------------------------------------------------- weather
def blend_weather(a, b, f):
    w = carla.WeatherParameters()
    for k in WEATHER_FIELDS:
        if hasattr(a, k) and hasattr(b, k):
            setattr(w, k, (1 - f) * getattr(a, k) + f * getattr(b, k))
    return w


class WeatherSchedule:
    """Starts at `start`, blends to `end` from t=at over `ramp` s (at < 0: never changes)."""
    def __init__(self, world, start, end, at, ramp):
        self.world, self.start, self.end, self.at, self.ramp = world, start, end, at, ramp
        self.w0 = getattr(carla.WeatherParameters, start, None)
        self.w1 = getattr(carla.WeatherParameters, end, None)
        self.label = start
        if self.w0 is not None:
            world.set_weather(self.w0)

    def update(self, t, tick, log):
        """Advance the blend; logs once when the change is complete. Returns the current label."""
        if self.w0 is None or self.w1 is None or self.at < 0 or t < self.at:
            return self.label
        f = min(1.0, (t - self.at) / max(self.ramp, 1e-3))
        if tick % 10 == 0 or f >= 1.0 and self.label != self.end:
            self.world.set_weather(blend_weather(self.w0, self.w1, f))
            label = self.end if f >= 1.0 else f"{self.start} -> {self.end} {int(f * 100)}%"
            if f >= 1.0 and self.label != self.end:
                log(f"{t:6.1f} weather is now {self.end}")
            self.label = label
        return self.label


# ----------------------------------------------------------------------------- cameras
def spawn_rgb_camera(world, width, height, fov, location, pitch, sensor_tick=None):
    """An RGB camera whose frames go into a queue. Returns (camera, queue)."""
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(width)); bp.set_attribute("image_size_y", str(height))
    bp.set_attribute("fov", str(fov))
    if sensor_tick is not None and bp.has_attribute("sensor_tick"):
        bp.set_attribute("sensor_tick", str(sensor_tick))
    cam = world.spawn_actor(bp, carla.Transform(carla.Location(*location), carla.Rotation(pitch=pitch)))
    q = queue.Queue()
    cam.listen(q.put)
    return cam, q


def set_camera_pose(cam, x, y, z, yaw, pitch):
    cam.set_transform(carla.Transform(carla.Location(x, y, z), carla.Rotation(pitch=pitch, yaw=yaw)))


def to_bgr(img):
    """CARLA BGRA image -> HxWx3 uint8 copy."""
    return np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
