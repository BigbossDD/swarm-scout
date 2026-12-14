"""Access to the perception stack and the CARLA traffic spawner in sim/drone_live.py.

Imported lazily: torch and the models load only in the simulator process, never in the
drone processes of --multiprocess mode. Any object with the same four attributes can be
used instead (the mock tests replace drone_live with a fake module).

    ART          folder with the exported models (det_B.pt, attr_best.pt)
    CHEN_RGB     colour name -> RGB used to paint cars (the valid --color values)
    Perception   Perception(det_path, attr_path, device)(frame_bgr) -> [detection dict]
    spawn_world  spawn_world(client, world, tm, args) -> (target actor, [traffic actor ids])

A detection dict: {"box": (x0, y0, x1, y1), "cls", "det_conf",
                   "make": {name: p}, "color": {name: p}, "type": {name: p}}
"""
from pathlib import Path


def load_backend():
    import drone_live as dl                    # sim/ is on sys.path (see sim/run_swarm.py)
    return dl


def load_perception(backend, args):
    attr = args.attr if Path(args.attr).exists() else str(backend.ART / args.attr)
    return backend.Perception(str(backend.ART / args.det), attr, device="cuda")
