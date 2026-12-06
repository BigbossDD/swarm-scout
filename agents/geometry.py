"""Camera geometry in CARLA / Unreal coordinates (x forward, y right, z up, degrees)."""
import math

import numpy as np


def basis(yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    right = np.array([-math.sin(y), math.cos(y), 0.0])
    up = np.array([-math.sin(p) * math.cos(y), -math.sin(p) * math.sin(y), math.cos(p)])
    return fwd, right, up


def focal(width, fov_deg):
    return width / (2 * math.tan(math.radians(fov_deg) / 2))


def pixel_to_ground(u, v, pose, width, height, fov_deg, ground_z=0.0):
    """Ray from the camera through pixel (u, v), intersected with the plane z = ground_z."""
    x, y, z, yaw, pitch = pose
    f = focal(width, fov_deg)
    fwd, right, up = basis(yaw, pitch)
    ray = fwd + ((u - width / 2) / f) * right - ((v - height / 2) / f) * up
    if ray[2] >= -1e-6:
        return None
    s = (ground_z - z) / ray[2]
    return float(x + s * ray[0]), float(y + s * ray[1])


def ground_to_pixel(gx, gy, pose, width, height, fov_deg, gz=0.0):
    """Inverse of pixel_to_ground (used by the offline test world and ground-truth checks)."""
    x, y, z, yaw, pitch = pose
    f = focal(width, fov_deg)
    fwd, right, up = basis(yaw, pitch)
    d = np.array([gx - x, gy - y, gz - z])
    depth = d @ fwd
    if depth <= 0.1:
        return None
    return width / 2 + f * (d @ right) / depth, height / 2 - f * (d @ up) / depth


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
