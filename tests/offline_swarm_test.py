"""
Offline test of the swarm logic (no CARLA, no GPU): a fake city with a moving target,
40 decoy cars and one look-alike that fools the detector from high altitude only.

  python tests/offline_swarm_test.py
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.drone_agent import DroneAgent, SwarmConfig  # noqa: E402
from agents.geometry import dist, ground_to_pixel  # noqa: E402
from comms.protocol import LocalBus  # noqa: E402

W, H = 300.0, 240.0
QUERY = {"make": "toyota", "color": "white", "type": "car"}


class Car:
    def __init__(self, rng, kind):
        self.kind, self.rng = kind, rng
        self.x, self.y = rng.uniform(0, W), rng.uniform(0, H)
        self.h = rng.uniform(0, 2 * math.pi)
        self.v = rng.uniform(5, 10)

    def step(self, dt):
        if self.rng.random() < 0.01:
            self.h += self.rng.choice([-1, 1]) * math.pi / 2
        self.x += self.v * math.cos(self.h) * dt
        self.y += self.v * math.sin(self.h) * dt
        if not (0 < self.x < W): self.h = math.pi - self.h; self.x = min(max(self.x, 1), W - 1)
        if not (0 < self.y < H): self.h = -self.h; self.y = min(max(self.y, 1), H - 1)


def fake_perception(pose, cars, cfg, rng):
    dets = []
    for car in cars:
        uv = ground_to_pixel(car.x, car.y, pose, cfg.width, cfg.height, cfg.fov)
        if uv is None or not (0 <= uv[0] < cfg.width and 0 <= uv[1] < cfg.height) or rng.random() < 0.1:
            continue
        half = 2.5 * cfg.width / (2 * math.tan(math.radians(cfg.fov) / 2)) / max(pose[2], 1)
        box = (int(uv[0] - half), int(uv[1] - half / 2), int(uv[0] + half), int(uv[1] + half / 2))
        if car.kind == "target":
            p = 0.95
        elif car.kind == "lookalike":
            p = 0.92 if pose[2] > 32 else 0.2          # fools the drone only from high up
        else:
            p = 0.05
        n = lambda: min(1, max(0, p + rng.gauss(0, 0.03)))
        dets.append({"box": box, "cls": "car", "det_conf": 0.9,
                     "make": {"toyota": n()}, "color": {"white": n()}, "type": {"car": 1.0}})
    return dets


def run(name, n=4, votes=2, seconds=400, kill=None, batteries=None, seed=1, verbose=False):
    rng = random.Random(seed)
    cfg = SwarmConfig(votes_needed=votes)
    cells = [(x + cfg.cell / 2, y + cfg.cell / 2) for x in range(0, int(W), int(cfg.cell))
             for y in range(0, int(H), int(cfg.cell))]
    bus = LocalBus()
    ground = bus.client("ground")
    batteries = batteries or [100] * n
    agents = [DroneAgent(f"drone_{i}", i, bus.client(f"drone_{i}"), cfg, QUERY, cells, (5.0, 5.0), batteries[i])
              for i in range(n)]
    target = Car(rng, "target")
    cars = [target, Car(rng, "lookalike")] + [Car(rng, "decoy") for _ in range(40)]

    dt, t, tick = 0.05, 0.0, 0
    lock_t, lock_ok, rejects, cands, handoffs, on_tgt, locked_ticks = None, None, 0, 0, [], 0, 0
    track_pos, killed = None, False
    while t < seconds:
        for a in agents:
            a.think(t)
        for a in agents:
            a.move(dt)
        for c in cars:
            c.step(dt)
        t += dt; tick += 1
        for i, a in enumerate(agents):
            if a.state not in ("DEAD", "LANDED") and (tick + i) % 3 == 0:
                a.perceive(t, fake_perception(a.pose(), cars, cfg, rng))
        for m in ground.receive():
            if m["type"] == "CANDIDATE": cands += 1
            if m["type"] == "REJECT": rejects += 1
            if m["type"] == "HANDOFF": handoffs.append((round(m["t"], 1), m["from"], m["reason"], m["to"]))
            if m["type"] == "LOCK" and lock_t is None:
                lock_t, lock_ok = m["t"], dist(m["pos"], (target.x, target.y)) < 15
            if m["type"] == "TRACK":
                track_pos = (m["pos"], m["t"])
            if verbose and m["type"] not in ("HEARTBEAT", "CLAIM", "CELL_DONE", "TRACK", "CAND_UPDATE"):
                print(f"  t={m['t']:6.1f} {m['from']:8s} {m['type']:10s} {({k: v for k, v in m.items() if k not in ('type','from','t')})}")
        if lock_t is not None:
            locked_ticks += 1
            if track_pos and t - track_pos[1] < 2 and dist(track_pos[0], (target.x, target.y)) < 15:
                on_tgt += 1
        if kill and not killed and lock_t is not None and t > lock_t + kill[1]:
            victim = next((a for a in agents if a.state == "TRACK"), None) if kill[0] == "tracker" else agents[kill[0]]
            if victim:
                victim.kill(); killed = True
                print(f"  [kill] {victim.id} at t={t:.1f}")
    cont = on_tgt / locked_ticks if locked_ticks else 0
    print(f"{name:32s} lock t={lock_t if lock_t is None else round(lock_t, 1)} correct={lock_ok} "
          f"candidates={cands} rejects={rejects} handoffs={len(handoffs)} track-on-target={cont:.2f} "
          f"states={[a.state for a in agents]}")
    for h in handoffs:
        print("   handoff", h)
    return lock_t, lock_ok, cont


if __name__ == "__main__":
    print("== scenarios ==")
    r1 = run("4 drones, 2 votes", verbose=True, seconds=250)
    r2 = run("4 drones, kill tracker +20s", kill=("tracker", 20), seconds=250, verbose=True)
    r3 = run("4 drones, tracker low battery", batteries=[40, 40, 100, 100], seconds=250, verbose=True)
    r4 = run("1 drone, 1 vote (baseline)", n=1, votes=1, seconds=250)
    r5 = run("2 drones, 2 votes", n=2, seconds=250)
    print("\n== time-to-lock over 10 seeds ==")
    for n in (1, 2, 4):
        times, ok, conts = [], 0, []
        for s in range(10):
            lt, lo, ct = run(f"  n={n} seed={s}", n=n, votes=1 if n == 1 else 2, seed=100 + s, seconds=250)
            conts.append(ct)
            if lt is not None:
                times.append(lt); ok += bool(lo)
        print(f"n={n}: locked {len(times)}/10, correct {ok}, median t={sorted(times)[len(times)//2] if times else None}, mean track-on-target={sum(conts)/len(conts):.2f}")
