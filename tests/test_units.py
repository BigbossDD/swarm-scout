"""Unit tests for the pure building blocks (no CARLA, no GPU, no broker). Takes ~1 s.

    python tests/test_units.py          # or: python -m pytest tests/test_units.py
"""
import math
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("carla", types.ModuleType("carla"))     # mission.world imports carla; unused here

from agents.drone_agent import DroneAgent, SwarmConfig  # noqa: E402
from agents.estimation import extrapolate, nearest, sighting_gate, smooth_velocity, target_score  # noqa: E402
from agents.support import next_junctions, relay_points  # noqa: E402
from comms import LocalBus, RadioClient  # noqa: E402
from mission.district import make_district  # noqa: E402
from mission.failures import FailureInjector  # noqa: E402
from mission.ground import describe  # noqa: E402
from mission.referee import Referee, new_metrics  # noqa: E402


# ----------------------------------------------------------------------------- agents
def test_estimation():
    assert extrapolate({"pos": (0, 0), "vel": (2, 1), "t": 10}, 12) == (4, 2)
    assert extrapolate({"pos": (0, 0), "vel": (1, 0), "t": 0}, 100, cap=4) == (4, 0)        # capped
    assert smooth_velocity((0, 0), (10, 0), 1.0, (0, 0)) == (4.0, 0.0)
    assert smooth_velocity((0, 0), (10, 0), 5.0, (1, 1)) == (1, 1)                         # too old: keep
    obs = [(0.9, (5, 0), "a"), (0.9, (1, 0), "b"), (0.1, (0, 0), "c")]
    assert nearest(obs, (0, 0), 0.5, 10)[2] == "b"
    assert nearest(obs, (0, 0), 0.5, 0.5) is None
    assert sighting_gate(10, 10, 20) == 5.0 and sighting_gate(10, 0, 20) == 20
    det = {"make": {"toyota": 0.8}, "color": {"white": 0.5}, "type": {"car": 1.0}}
    assert abs(target_score(det, {"make": "toyota", "color": "white", "type": "car"}) - 0.4) < 1e-9


def test_support_geometry():
    js = [(50, 0), (-50, 0), (0, 300), (5, 0)]
    assert next_junctions(js, (0, 0), (10, 0)) == [(50, 0)]                 # ahead only, not too close / far
    assert relay_points((0, 0), (300, 0), math.inf, 0.75, 4) == []
    pts = relay_points((0, 0), (300, 0), 150, 0.75, 4)
    assert len(pts) == 2 and pts[0] == (100, 0)


def _agent(drone_id="drone_0", idx=0, bus=None):
    bus = bus or LocalBus()
    cfg = SwarmConfig()
    a = DroneAgent(drone_id, idx, None, cfg, {"make": "toyota", "color": "white", "type": "car", "plate": "11-11111"},
                   [(100, 0), (200, 0)], (0, 0))
    a.bus = RadioClient(bus.client(drone_id), lambda: a.pos)
    return a, bus


def test_agent_state_handlers_exist():
    a, _ = _agent()
    for st in ("SEARCH", "VERIFY", "CONFIRM", "IDCHECK", "TRACK", "OVERWATCH", "RTB", "CHARGING"):
        a.state = st
        assert a._handler("_decide"), st
    for st in ("SEARCH", "VERIFY", "CONFIRM", "IDCHECK", "TRACK", "REACQUIRE"):
        a.state = st
        assert a._handler("_perceive"), st


def test_agent_claims_a_cell_and_flies():
    a, bus = _agent()
    listener = bus.client("ground")
    a.think(0.0)
    assert a.my_cell == 0
    types_sent = {m["type"] for m in listener.receive()}
    assert {"HEARTBEAT", "CLAIM"} <= types_sent
    x0 = a.x
    a.move(1.0)
    assert a.x > x0                                              # heading for cell 0 at (100, 0)


def test_low_battery_returns_to_base():
    a, _ = _agent()
    a.battery = 10
    a.think(0.0)
    assert a.state == "RTB"


def test_lock_message_makes_tracker():
    a, _ = _agent()
    a._on_LOCK({"cid": "x-c1", "pos": (5, 5), "tracker": "drone_0", "t": 1.0, "from": "drone_1"})
    assert a.state == "TRACK" and a.lock_info == (1.0, (5, 5))
    b, _ = _agent("drone_1", 1)
    b._on_LOCK({"cid": "x-c1", "pos": (5, 5), "tracker": "drone_0", "t": 1.0, "from": "drone_0"})
    assert b.state == "OVERWATCH"


# ----------------------------------------------------------------------------- comms
def test_radio_range_and_relay():
    bus = LocalBus()
    pos = {"a": (0, 0), "b": (100, 0), "c": (200, 0)}
    r = {n: RadioClient(bus.client(n), (lambda n=n: pos[n]), radio_range=120) for n in pos}
    r["a"].publish("HEARTBEAT", 0.0)
    assert [m["type"] for m in r["c"].receive()] == []           # out of range of a
    assert len(r["b"].receive()) == 1                           # b hears it and relays
    assert len(r["c"].receive()) == 1                           # c hears b's relay


# ----------------------------------------------------------------------------- mission
def test_district_tiles_exactly():
    d = make_district([[0, 0], [400, 300]], margin=15, max_cell=60)
    assert len(d.cells) == d.nx * d.ny
    assert d.cell_size[0] <= 60 and d.cell_size[1] <= 60
    assert abs(d.nx * d.cell_size[0] - (d.dhi[0] - d.dlo[0])) < 1e-6     # covers the district edge to edge
    assert d.contains((200, 150)) and not d.contains((-5, -5))


def test_referee_success_deadline_escape():
    args = types.SimpleNamespace(handover=5, deadline=20, keep_running=False)
    d = make_district([[0, 0], [400, 300]], 15, 60)
    lines = []
    m = new_metrics("ClearNoon")
    r = Referee(args, d, m, lines.append)
    t = 0.0
    while m["outcome"] is None:
        t += 0.1
        r.update(t, 0.1, (100, 100), (101, 100))                # ground is right
    assert m["outcome"] == "SUCCESS" and abs(m["outcome_t"] - 5.0) < 0.2
    m2 = new_metrics("x"); r2 = Referee(args, d, m2, lines.append)
    for k in range(1, 202):
        r2.update(k * 0.1, 0.1, None, (100, 100))
    assert m2["outcome"] == "FAIL" and "deadline" in r2.verdict[1]
    m3 = new_metrics("x"); r3 = Referee(args, d, m3, lines.append)
    for k in range(1, 170):
        r3.update(k * 0.1, 0.1, None, (-100, -100))             # outside the district, no lock
    assert m3["outcome"] == "FAIL" and "escaped" in r3.verdict[1]


def test_failure_injection():
    m = new_metrics("x"); m["t_lock"] = 10.0
    tracker = types.SimpleNamespace(id="drone_2", state="TRACK")
    killed = []
    f = FailureInjector("tracker+20", m, lambda s: None)
    f.step([tracker], 25.0, killed.append); assert not killed
    f.step([tracker], 30.0, killed.append); assert killed == [tracker] and m["killed"] == "drone_2@30.0"


def test_describe_message():
    assert describe({"type": "HEARTBEAT", "t": 1, "from": "d"}) is None
    line = describe({"type": "REJECT", "t": 3.0, "from": "drone_1", "cid": "drone_0-c4", "plate": "12-34567",
                     "reason": "plate 12-34567 is not the target"})
    assert line == "   3.0 drone_1: REJECT c4 plate 12-34567 (12-34567 != target)"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} tests passed")
