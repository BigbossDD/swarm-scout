"""
Mission: sets up a SwarmScout run in CARLA, steps it, scores it, and cleans up.

One simulation tick (Mission.step) runs these stages in order:

    1. swarm      every drone thinks (radio, auctions, decisions) and moves      swarm.py / agents/
    2. world      cameras follow the drones' true poses; CARLA advances one tick  sensors.py / world.py
    3. suspect    weather changes, the suspect shoots at low drones and evades   world.py / suspect.py
    4. sensing    each camera frame -> perception -> that drone's perceive()     sensors.py / perception.py
    5. ground     the base station hears the radio and updates the operator map  ground.py
    6. scoring    lock correctness, time on target, handover / deadline / escape referee.py
    7. failures   --kill injection                                               failures.py
    8. display    live screen and --record video                                 display.py

Agents never read ground truth. The runner uses it only (a) to simulate the close-range
plate reader and the suspect noticing low drones, and (b) to score the mission.
"""
import json
import math
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from agents.drone_agent import SwarmConfig
from agents.geometry import dist
from comms import LocalBus, MqttBus

from .cli import parse_args
from .district import make_district
from .failures import FailureInjector
from .ground import GroundStation
from .missionlog import MissionLog
from .perception import load_backend, load_perception
from .referee import LockScorer, Referee, new_metrics
from .sensors import DroneCameras, PlateReader, SpectatorCamera, wants_plates
from .suspect import Suspect
from .swarm import Swarm
from .world import Sim, WeatherSchedule, junction_centers, make_plate, spawn_twins

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_KEYS = ("outcome", "outcome_t", "drones_shot", "dropouts", "weather", "t_first_cand", "t_lock", "lock_correct",
                "lock_err_m", "ground_aware_t", "candidates", "rejects", "plate_rejects", "losses", "reacquire_s",
                "evasions", "killed", "track_on_target", "relayed_msgs", "agent_stats", "perception_ms_mean",
                "perception_ms_p95", "final_states")


def swarm_config(args, ground_z, radio):
    """Drone parameters that come from the command line (the rest are SwarmConfig defaults)."""
    return SwarmConfig(votes_needed=args.votes, speed=args.speed, battery_drain=args.drain, charge_rate=args.charge_rate,
                       ground_z=ground_z, width=args.width, height=args.height, fov=args.fov,
                       plate_check=not args.no_plate, intercept=not args.no_intercept, radio_range=radio,
                       gps_sigma=args.gps_noise, auction_window=0.6 + 2 * args.delay[1])


class Mission:
    def __init__(self, args, backend):
        self.args, self.backend = args, backend
        self.rng = random.Random(args.seed)
        random.seed(args.seed); np.random.seed(args.seed)
        self.out = Path(args.out) if args.out else ROOT / "runs" / "swarm" / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out.mkdir(parents=True, exist_ok=True)
        self.radio = args.radio_range if args.radio_range > 0 else math.inf
        self.perception = load_perception(backend, args)
        self.dt = args.dt
        # created in setup(); listed here so teardown() can always run
        self.sim = self.target = self.cameras = self.spectator = self.swarm = self.ground = self.screen = None
        self.traffic, self.twins = [], []

    # ------------------------------------------------------------------ setup
    def setup(self):
        a = self.args
        self.sim = sim = Sim(a.dt, a.seed)
        sps = sim.spawn_points()
        self.ground_z = float(np.median([p.location.z for p in sps])) - 0.5
        self.cfg = cfg = swarm_config(a, self.ground_z, self.radio)
        self.district = d = make_district([[p.location.x, p.location.y] for p in sps], a.district_margin, cfg.cell)
        self.junctions = junction_centers(sim.world)
        print(f"[map] {sim.map.name}  {d.describe()}  {len(self.junctions)} junctions  base {d.base[0]:.0f},{d.base[1]:.0f}  "
              f"radio {'unlimited' if not math.isfinite(self.radio) else f'{self.radio:.0f} m'}")
        self.bus = MqttBus() if a.bus == "mqtt" else LocalBus()
        self.clock = [0.0]
        self.m = new_metrics(a.weather_start)
        self.log = MissionLog(self.out)

        a.alt = cfg.search_alt
        self._spawn_target_and_decoys(sps)
        self.cameras = DroneCameras(sim.world, a.drones, a, d.base, cfg.search_alt, self.rng)
        if not a.headless:
            from .display import MissionScreen
            self.screen = MissionScreen(self)
            if self.screen.wants_spectator:
                self.spectator = SpectatorCamera(sim.world, d.base, a.dt * a.every)   # render only as often as shown
        self.swarm = Swarm(a, cfg, self.query, d, self.junctions, self.bus, self.radio, self.clock)
        self.ground = GroundStation(self.bus, d.base, self.radio, a, self.clock, self.m, self.log, self.log.jsonl)
        self.weather = WeatherSchedule(sim.world, a.weather_start, a.weather_end, a.weather_at, a.weather_ramp)
        print(f"[swarm] {a.drones} drones | plate check {cfg.plate_check} | intercept {cfg.intercept} | bus {a.bus}")
        self.cameras.warm_up(sim)

        self.scorer = LockScorer(self.m)
        self.referee = Referee(a, d, self.m, self.log)
        self.failures = FailureInjector(a.kill, self.m, self.log)
        self.last_dets = [[] for _ in range(len(self.swarm))]
        self.dead_reason, self.latencies = {}, []
        self.t, self.tick = 0.0, 0

    def _spawn_target_and_decoys(self, sps):
        a, sim, d = self.args, self.sim, self.district
        self.target, self.traffic = self.backend.spawn_world(sim.client, sim.world, sim.tm, a)
        inside = [sp for sp in sps if d.contains((sp.location.x, sp.location.y))
                  and dist((sp.location.x, sp.location.y), (d.dlo[0], d.dlo[1])) > 80]
        if inside:                                            # start the suspect inside the district
            self.target.set_transform(random.choice(inside))
        self.twins = spawn_twins(sim.world, sim.tm, self.target, a.twins, self.backend.CHEN_RGB[a.color])
        self.suspect = Suspect(sim.tm, self.target, a, self.rng)
        ids = self.traffic + [t.id for t in self.twins] + [self.target.id]
        self.plates = {aid: make_plate(self.rng) for aid in ids}
        self.query = {"make": a.make, "color": a.color, "type": a.type, "plate": self.plates[self.target.id]}
        self.reader = PlateReader(sim.world, self.plates, a, self.rng, self.ground_z)
        print(f"[target] {self.target.type_id} {a.color}, plate {self.plates[self.target.id]}  | twins: {len(self.twins)} "
              f"({', '.join(self.plates[t.id] for t in self.twins)})  | evasive: {not a.no_evasive}")

    # ------------------------------------------------------------------ one tick
    def step(self):
        """Advance the mission by one tick. Returns False when the mission should stop."""
        a, m, dt = self.args, self.m, self.dt
        sw, scr = self.swarm, self.screen
        self.clock[0] = self.t
        sw.step(self.t, dt)                                                   # 1. swarm
        self.cameras.follow(sw)                                               # 2. world
        if scr is not None and scr.spectating:
            self.spectator.move(scr.camera_pose(list(sw), self.t))
        fid = self.sim.tick()
        self.t += dt; self.tick += 1
        t = self.t
        if self.spectator is not None:
            self.spectator.poll(keep=scr.spectating)
        try:
            tl = self.target.get_location(); gt = (tl.x, tl.y)
        except RuntimeError:                               # CARLA removed the car (crash / fell off map)
            self.referee.abort(t)
            self.target = None
            return False
        self.scorer.record(t, gt)
        level = self.suspect.escalation(t)

        m["weather"] = self.weather.update(t, self.tick, self.log)          # 3. suspect and weather
        self.suspect.shoot(sw, tl, dt, self._shot_down)
        if self.suspect.react(sw, tl, t, self.tick, level):
            m["evasions"] += 1
            self.log(f"{t:6.1f} !!! suspect noticed a drone - evading")

        self._sense(t, fid)                                                   # 4. sensing
        self.ground.receive(t, gt)                                            # 5. ground station
        self.scorer.update(sw, t, gt)                                         # 6. scoring
        self.referee.update(t, dt, self.ground.estimate(t), gt)
        if self.referee.should_stop(t):
            return False
        self.failures.step(sw, t, self._destroyed)                            # 7. failure injection
        if scr is not None and self.tick % a.every == 0:                      # 8. display
            scr.render(t, gt, self._twin_positions())
        if a.after_lock and m["t_lock"] is not None and t >= m["t_lock"] + a.after_lock:
            return False
        return True

    def _sense(self, t, fid):
        a, sw = self.args, self.swarm
        need_plates = any(wants_plates(ag) for ag in sw)
        if need_plates:
            self.reader.refresh(self.tick)
        for i in range(len(sw)):
            img = self.cameras.wait_frame(i, fid)
            ag = sw.agents[i]
            if self.cameras.roll_dropout(i, t, self.dt, ag):
                self.m["dropouts"] += 1
            if self.cameras.is_dropped(i, t):
                self.last_dets[i] = []
                continue
            if (self.tick + i) % a.every == 0 and ag.state not in ("DEAD", "CHARGING", "RTB"):
                frame = self.cameras.store(i, img)
                t0 = time.perf_counter()
                self.last_dets[i] = self.perception(frame)
                self.latencies.append((time.perf_counter() - t0) * 1000)
                sw.observe(i, t, self.last_dets[i], self.reader, need_plates)

    def _shot_down(self, ag):
        ag.kill()
        self.dead_reason[ag.id] = "SHOT DOWN"
        self.m["drones_shot"] += 1
        self.log(f"{self.t:6.1f} XXX {ag.id} brought down by the suspect")

    def _destroyed(self, ag):
        ag.kill()
        self.dead_reason[ag.id] = "LINK LOST"

    def _twin_positions(self):
        out = []
        for tw in self.twins:
            try:
                out.append((tw.get_location().x, tw.get_location().y))
            except RuntimeError:
                pass                                    # twin removed by the simulator
        return out

    def map_state(self):
        """What the operator's map shows about the mission rules (display.py)."""
        a, d = self.args, self.district
        return {"district": (d.dlo, d.dhi), "cell_size": d.cell_size, "deadline": a.deadline, "handover": a.handover,
                "streak": self.referee.streak, "outcome": self.referee.verdict, "weather": self.weather.label}

    # ------------------------------------------------------------------ run / results
    def run(self):
        scr = self.screen
        while self.t < self.args.duration:
            if scr is not None:
                if not scr.handle_keys(len(self.swarm)):
                    break
                if scr.paused:
                    continue
            if not self.step():
                break

    def summary(self):
        lat = np.array(self.latencies) if self.latencies else np.zeros(1)
        agent_stats = Counter()
        for ag in self.swarm:
            agent_stats.update(ag.stats)
        return {**vars(self.args), **self.m, "t_end": round(self.t, 1),
                "track_on_target": self.scorer.on_target(),
                "messages_heard_by_ground": dict(self.ground.msg_count),
                "relayed_msgs": sum(ag.bus.stats["relayed"] for ag in self.swarm),
                "agent_stats": dict(agent_stats),
                "perception_ms_mean": round(float(lat.mean()), 1),
                "perception_ms_p95": round(float(np.percentile(lat, 95)), 1),
                "final_states": {ag.id: ag.state + (f"/{ag.role}" if ag.role else "") for ag in self.swarm},
                "target_plate": self.query["plate"]}

    def save_summary(self):
        s = self.summary()
        (self.out / "summary.json").write_text(json.dumps(s, indent=2))
        print("\n===== mission summary =====")
        for k in SUMMARY_KEYS:
            print(f"{k:20s} {s[k]}")
        print(f"saved to             {self.out}")
        return s

    def teardown(self):
        """Release everything, even after a crash: windows, drone processes, sensors, actors, sync mode."""
        if getattr(self, "log", None):
            self.log.close()
        if self.screen is not None:
            self.screen.close()
        if self.swarm is not None:
            self.swarm.stop()
        if self.ground is not None:
            self.ground.close()
        if self.cameras is not None:
            self.cameras.destroy()
        if self.spectator is not None:
            self.spectator.destroy()
        if self.sim is not None:
            ids = self.traffic + [tw.id for tw in self.twins] + ([self.target.id] if self.target else [])
            self.sim.destroy(ids)
            self.sim.close()


def main(argv=None):
    backend = load_backend()
    args = parse_args(argv, color_choices=list(backend.CHEN_RGB))
    mission = Mission(args, backend)
    try:
        mission.setup()
        mission.run()
        mission.save_summary()
    finally:
        mission.teardown()
