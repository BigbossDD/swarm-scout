"""Simulated drone sensors: the RGB cameras (with dropouts) and the close-range plate reader.

These are the only places where ground truth reaches a drone, and only in the form a real
sensor would give it (a camera image, or a plate string when the car is close enough).
"""
import math
import queue

import cv2
import numpy as np

from agents.geometry import ground_to_pixel

from .world import set_camera_pose, spawn_rgb_camera, to_bgr

PLATE_READ_RATE = 0.75       # chance a close-range read succeeds


class PlateReader:
    """Simulated close-range plate reader: returns the plate of the car inside a detection box,
    only if that car is within plate_range metres of the drone camera (75 % read rate)."""
    def __init__(self, world, plates, args, rng, ground_z):
        self.world, self.plates, self.args, self.rng, self.gz = world, plates, args, rng, ground_z
        self._locs, self._tick = {}, -1

    def refresh(self, tick):
        """Look up every plated car's position (once per tick, only when some drone is scanning)."""
        if tick != self._tick:
            self._tick = tick
            self._locs = {a.id: a.get_location() for a in self.world.get_actors(list(self.plates))}

    def for_drone(self, pose):
        """A read(det) function for a drone at `pose` (its TRUE pose: the sensor is where the drone is)."""
        def read(det):
            x0, y0, x1, y1 = det["box"]
            pw, ph = 0.2 * (x1 - x0) + 2, 0.2 * (y1 - y0) + 2
            best = None
            for aid, l in self._locs.items():
                if math.hypot(l.x - pose[0], l.y - pose[1]) > 40:
                    continue
                uv = ground_to_pixel(l.x, l.y, pose, self.args.width, self.args.height, self.args.fov, l.z)
                if uv and x0 - pw <= uv[0] <= x1 + pw and y0 - ph <= uv[1] <= y1 + ph:
                    c = math.hypot(uv[0] - (x0 + x1) / 2, uv[1] - (y0 + y1) / 2)
                    if best is None or c < best[0]:
                        best = (c, aid, l)
            if best is None:
                return None
            _, aid, l = best
            slant = math.dist((pose[0], pose[1], pose[2]), (l.x, l.y, l.z))
            return self.plates[aid] if slant <= self.args.plate_range and self.rng.random() < PLATE_READ_RATE else None
        return read


def wants_plates(agent):
    """Is this drone doing a close-range plate check right now?"""
    return agent.state in ("CONFIRM", "IDCHECK") or (agent.state == "TRACK" and agent.reverify)


class DroneCameras:
    """One downward RGB camera per drone, moved to the drone's TRUE pose every tick.
    Also simulates camera dropouts (link loss for 1-3 s at `dropout_rate` per minute)."""
    def __init__(self, world, n, args, base, alt, rng):
        self.args, self.rng = args, rng
        self.cams, self.queues = [], []
        for _ in range(n):
            cam, q = spawn_rgb_camera(world, args.width, args.height, args.fov, (base[0], base[1], alt), -90)
            self.cams.append(cam); self.queues.append(q)
        self.frames = [np.zeros((args.height, args.width, 3), np.uint8) for _ in range(n)]
        self.drop_until = [0.0] * n

    def warm_up(self, sim, ticks=40):
        for _ in range(ticks):
            f = sim.tick()
            for q in self.queues:
                while q.get(timeout=10).frame < f:
                    pass

    def follow(self, agents):
        for a, cam in zip(agents, self.cams):
            x, y, z, yaw, pitch = a.true_pose()                # the camera is where the drone REALLY is
            set_camera_pose(cam, x, y, max(z, 0.5), yaw, pitch)

    def wait_frame(self, i, fid):
        """The image of camera i for simulator frame fid."""
        img = self.queues[i].get(timeout=10)
        while img.frame < fid:
            img = self.queues[i].get(timeout=10)
        return img

    def roll_dropout(self, i, t, dt, agent):
        """Maybe start a 1-3 s dropout on camera i; returns True if one started."""
        a = self.args
        if a.dropout_rate > 0 and t > self.drop_until[i] and agent.state != "DEAD" \
                and self.rng.random() < a.dropout_rate / 60 * dt:
            self.drop_until[i] = t + self.rng.uniform(1, 3)
            return True
        return False

    def is_dropped(self, i, t):
        return t < self.drop_until[i]

    def store(self, i, img):
        self.frames[i] = to_bgr(img)
        return self.frames[i]

    def destroy(self):
        for c in self.cams:
            c.stop(); c.destroy()


class SpectatorCamera:
    """The director's free camera (chase / overview). Non-blocking: keeps the newest frame."""
    W, H, FOV = 960, 720, 80

    def __init__(self, world, base, sensor_tick):
        self.cam, self.q = spawn_rgb_camera(world, self.W, self.H, self.FOV, (base[0], base[1], 120), -60,
                                            sensor_tick=sensor_tick)
        self.frame = np.zeros((self.H, self.W, 3), np.uint8)

    def move(self, pose):
        set_camera_pose(self.cam, *pose)

    def poll(self, keep):
        latest = None
        while True:
            try:
                latest = self.q.get_nowait()
            except queue.Empty:
                break
        if latest is not None and keep:
            f = to_bgr(latest)
            if f.shape[:2] != (self.H, self.W):
                f = cv2.resize(f, (self.W, self.H))
            self.frame = f
        return self.frame

    def destroy(self):
        self.cam.stop(); self.cam.destroy()
