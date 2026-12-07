"""
Offline test of the swarm logic (no CARLA, no GPU).

Fake grid city (roads every 60 m, junctions at crossings, two tunnels where cars are
invisible) with:
  * the target car (evasive: speeds up and turns when a drone comes close)
  * identical twins (same model + color, different plates)
  * one look-alike that fools the detector only from high altitude
  * ordinary traffic
Every car has a plate; a simulated reader returns it only from <= 18 m.

  python tests/offline_swarm_test.py            # scenarios + multi-seed comparisons
"""
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.drone_agent import DroneAgent, SwarmConfig  # noqa: E402
from agents.geometry import dist, ground_to_pixel  # noqa: E402
from comms.protocol import LocalBus, RadioClient  # noqa: E402

W, H, ROAD = 300.0, 240.0, 60.0
JUNCTIONS = [(x, y) for x in range(0, int(W) + 1, int(ROAD)) for y in range(0, int(H) + 1, int(ROAD))]
TUNNELS = [((115, 125), (20, 100)), ((170, 250), (175, 185))]       # (x range, y range)
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def in_tunnel(x, y):
    return any(a <= x <= b and c <= y <= d for (a, b), (c, d) in TUNNELS)


class Car:
    def __init__(self, rng, kind, plate):
        self.rng, self.kind, self.plate = rng, kind, plate
        if rng.random() < 0.5:
            self.x, self.y, self.d = rng.choice(range(0, int(W) + 1, int(ROAD))), rng.uniform(0, H), rng.choice(DIRS[2:])
        else:
            self.x, self.y, self.d = rng.uniform(0, W), rng.choice(range(0, int(H) + 1, int(ROAD))), rng.choice(DIRS[:2])
        self.v0 = rng.uniform(6, 9) if kind != "target" else 9.0
        self.evade_until = -1

    def step(self, dt, t, drones):
        if self.kind == "target":
            for p in drones:                               # notices a drone flying close and low
                if math.dist((p[0], p[1], p[2]), (self.x, self.y, 0)) < 22:
                    self.evade_until = t + 15
        v = 14.0 if t < self.evade_until else self.v0
        nx, ny = self.x + self.d[0] * v * dt, self.y + self.d[1] * v * dt
        for jx, jy in JUNCTIONS:                           # crossing a junction: maybe turn
            if (min(self.x, nx) <= jx <= max(self.x, nx) and abs(self.y - jy) < 1e-6 and self.d[0]) or \
               (min(self.y, ny) <= jy <= max(self.y, ny) and abs(self.x - jx) < 1e-6 and self.d[1]):
                opts = [d for d in DIRS if d != (-self.d[0], -self.d[1])
                        and 0 <= jx + d[0] * 1 <= W and 0 <= jy + d[1] * 1 <= H]
                turn_p = 0.6 if t < self.evade_until else 0.35
                nd = self.rng.choice(opts) if (self.rng.random() < turn_p or self.d not in opts) else self.d
                if nd != self.d:
                    self.d = nd
                    nx, ny = jx, jy
                break
        if not (0 <= nx <= W and 0 <= ny <= H):
            self.d = (-self.d[0], -self.d[1]); nx, ny = min(max(nx, 0), W), min(max(ny, 0), H)
        self.x, self.y = nx, ny


def fake_perception(pose, cars, cfg, rng):
    dets = []
    for car in cars:
        if in_tunnel(car.x, car.y):
            continue
        uv = ground_to_pixel(car.x, car.y, pose, cfg.width, cfg.height, cfg.fov)
        if uv is None or not (0 <= uv[0] < cfg.width and 0 <= uv[1] < cfg.height) or rng.random() < 0.08:
            continue
        half = 2.5 * cfg.width / (2 * math.tan(math.radians(cfg.fov) / 2)) / max(pose[2], 1)
        box = (int(uv[0] - half), int(uv[1] - half / 2), int(uv[0] + half), int(uv[1] + half / 2))
        p = {"target": 0.95, "twin": 0.95, "lookalike": 0.92 if pose[2] > 32 else 0.2}.get(car.kind, 0.05)
        n = lambda: min(1, max(0, p + rng.gauss(0, 0.03)))
        dets.append({"box": box, "_car": car, "make": {"toyota": n()}, "color": {"white": n()}, "type": {"car": 1.0}})
    return dets


def plate_reader_for(pose, rng):
    def read(det):
        car = det["_car"]
        slant = math.dist((pose[0], pose[1], pose[2]), (car.x, car.y, 0))
        return car.plate if slant <= 18 and rng.random() < 0.75 else None
    return read


def run(name, n=4, seconds=300, seed=1, plate=True, votes=2, twins=3, radio=math.inf, intercept=True,
        batteries=None, drain=0.25, kill=None, verbose=False, quiet=False):
    rng = random.Random(seed)
    plates = [f"{rng.randint(10, 99)}-{rng.randint(10000, 99999)}" for _ in range(60)]
    cars = [Car(rng, "target", plates[0])] + [Car(rng, "twin", plates[i + 1]) for i in range(twins)] + \
           [Car(rng, "lookalike", plates[10])] + [Car(rng, "decoy", plates[11 + i]) for i in range(35)]
    target = cars[0]
    cfg = SwarmConfig(votes_needed=votes, plate_check=plate, radio_range=radio, intercept=intercept, battery_drain=drain)
    cells = [(x + cfg.cell / 2, y + cfg.cell / 2) for x in range(0, int(W), int(cfg.cell)) for y in range(0, int(H), int(cfg.cell))]
    base = (-10.0, -10.0)
    bus = LocalBus()
    query = {"make": "toyota", "color": "white", "type": "car", "plate": target.plate}
    agents = []
    batteries = batteries or [100] * n
    for i in range(n):
        a = DroneAgent(f"drone_{i}", i, None, cfg, query, cells, base, batteries[i], junctions=JUNCTIONS)
        a.bus = RadioClient(bus.client(a.id), (lambda a=a: a.pos), radio)
        agents.append(a)
    ground = RadioClient(bus.client("ground"), lambda: base, radio, relay=False)

    dt, t, tick = 0.1, 0.0, 0
    M = Counter()
    lock_t = lock_ok = None
    lost_at, reacq, track = None, [], None
    on, locked_ticks, killed = 0, 0, False
    ground_heard_track, ground_t = 0, None
    hist = {}
    while t < seconds:
        hist[round(t, 1)] = (target.x, target.y)
        for a in agents:
            a.think(t)
        for a in agents:
            a.move(dt)
        poses = [a.pose() for a in agents if a.state not in ("DEAD", "CHARGING")]
        for c in cars:
            c.step(dt, t, poses)
        t += dt; tick += 1
        for i, a in enumerate(agents):
            if a.state not in ("DEAD", "CHARGING", "RTB") and (tick + i) % 2 == 0:
                a.perceive(t, fake_perception(a.pose(), cars, cfg, rng), plate_reader_for(a.pose(), rng))
        for m in ground.receive():
            M[m["type"]] += 1
            typ = m["type"]
            if typ in ("LOCK", "TRACK") and ground_t is None:
                ground_t = t                                   # when the ground station first learned of it
            if typ == "REJECT" and m.get("plate"):
                M["plate_rejects"] += 1
            if typ == "HANDOFF":
                lost_at = m["t"]
            if typ == "TRACK":
                track = (m["pos"], m["t"]); ground_heard_track += 1
                if lost_at is not None and dist(m["pos"], (target.x, target.y)) < 12:
                    reacq.append(m["t"] - lost_at); lost_at = None
            if verbose and typ not in ("HEARTBEAT", "CLAIM", "CELL_DONE", "TRACK", "CAND_UPDATE", "BID"):
                extra = {k: v for k, v in m.items() if k in ("cid", "kind", "winner", "plate", "reason", "tracker")}
                print(f"   t={m['t']:6.1f} {m['from']:8s} {typ:9s} {extra}")
        if lock_t is None:
            li = [a.lock_info for a in agents if getattr(a, "lock_info", None)]
            if li:
                lt, lp = min(li)
                lock_t, lock_ok = lt, dist(lp, hist.get(round(lt, 1), (target.x, target.y))) < 12
        if lock_t is not None:
            locked_ticks += 1
            if track and t - track[1] < 2 and dist(track[0], (target.x, target.y)) < 10:
                on += 1
        if kill and not killed and lock_t is not None and t > lock_t + kill:
            v = next((a for a in agents if a.state == "TRACK"), None)
            if v:
                v.kill(); killed = True
                if verbose: print(f"   [kill] {v.id} at t={t:.1f}")
    cont = on / locked_ticks if locked_ticks else 0.0
    relayed = sum(a.bus.stats["relayed"] for a in agents)
    M["gossip"] = sum(a.stats["gossip_locks"] for a in agents)
    M["swaps"] = sum(a.stats["swaps_caught"] for a in agents)
    charges = sum(a.stats["charges"] for a in agents)
    roles = Counter(a.role for a in agents if a.role)
    res = dict(ground_t=ground_t, lock_t=lock_t, ok=lock_ok, cont=cont, plate_rejects=M["plate_rejects"], rejects=M["REJECT"],
               auctions=M["AUCTION"], losses=M["HANDOFF"], reacq=reacq, relayed=relayed, charges=charges)
    if not quiet:
        print(f"{name:40s} lock={None if lock_t is None else round(lock_t, 1)} ground-knows={ground_t and round(ground_t, 1)} correct={lock_ok} "
              f"on-target={cont:.2f} rejects={M['REJECT']} (plate {M['plate_rejects']}) auctions={M['AUCTION']} "
              f"losses={M['HANDOFF']} reacq={[round(r, 1) for r in reacq]} relayed={relayed} charges={charges} "
               f"gossip={M['gossip']} swaps-caught={M['swaps']} roles={dict(roles)} states={[a.state for a in agents]}")
    return res


def many(label, seeds=12, **kw):
    rs = [run(label, seed=200 + s, quiet=True, **kw) for s in range(seeds)]
    locked = [r for r in rs if r["lock_t"] is not None]
    ok = sum(bool(r["ok"]) for r in locked)
    re = [x for r in rs for x in r["reacq"]]
    med = sorted(r["lock_t"] for r in locked)[len(locked) // 2] if locked else None
    gd = sorted(r["ground_t"] - r["lock_t"] for r in locked if r["ground_t"] is not None)
    gmed = round(gd[len(gd) // 2], 1) if gd else None
    print(f"{label:40s} correct lock {ok}/{len(rs)}  median lock {med and round(med, 1)}s  "
          f"on-target {sum(r['cont'] for r in rs) / len(rs):.2f}  losses {sum(r['losses'] for r in rs)}  "
          f"median re-acquire {round(sorted(re)[len(re) // 2], 1) if re else None}  ground delay {gmed}")


if __name__ == "__main__":
    print("== scenarios ==")
    run("A. full system (plates, 3 twins, evasive)", verbose=True)
    run("B. radio range 150 m (relays)", radio=150)
    run("C. low battery tracker + charging", batteries=[60, 60, 60, 60], drain=0.6, seconds=400)
    run("D. kill tracker", kill=20)
    run("E. single drone with plate check", n=1, votes=1)
    print("\n== comparisons over 12 seeds ==")
    many("appearance only, 1 drone (baseline)", n=1, votes=1, plate=False)
    many("appearance only, 4 drones, 2 views", plate=False)
    many("plates, 4 drones", plate=True)
    many("plates, 4 drones, NO intercept", plate=True, intercept=False)
    many("plates, 4 drones, radio 150 m", plate=True, radio=150)
