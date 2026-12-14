"""Building and stepping the swarm, either in-process or one OS process per drone.

    Swarm.step(t, dt)            every drone thinks (reads radio, decides) and moves
    Swarm.observe(i, t, dets, ..) hands drone i what its own camera / plate reader produced

In-process mode calls DroneAgent directly. --multiprocess starts mission/drone_proc.py
processes that talk to each other only over MQTT; the simulator steps them in lockstep.
"""
import dataclasses
import math

from agents.drone_agent import DroneAgent
from comms import RadioClient

from .sensors import wants_plates


class Swarm:
    def __init__(self, args, cfg, query, district, junctions, bus, radio, clock):
        self.multiprocess = args.multiprocess
        batteries = [float(b) for b in args.battery.split(",")] if args.battery else [100.0] * args.drones
        batteries += [100.0] * (args.drones - len(batteries))
        self.agents = []
        for i in range(args.drones):
            a = DroneAgent(f"drone_{i}", i, None, cfg, query, district.cells, district.base, batteries[i],
                           junctions=junctions)
            a.bus = RadioClient(bus.client(a.id), (lambda a=a: a.true_pose()[:2]), radio, loss=args.pkt_loss,
                                delay=tuple(args.delay), now_fn=lambda: clock[0], seed=args.seed)
            self.agents.append(a)
        if self.multiprocess:
            self._start_processes(args, cfg, query, district, junctions, batteries, radio)
        self.pending_obs = [None] * len(self.agents)

    def _start_processes(self, args, cfg, query, district, junctions, batteries, radio):
        import multiprocessing as mp
        from .drone_proc import ProcAgent
        if args.bus != "mqtt":
            raise SystemExit("--multiprocess needs the MQTT broker (drop --bus local)")
        for a in self.agents:                                   # in-process drafts -> real processes
            a.bus.close()
        ctx = mp.get_context("spawn")
        specs = [{"id": f"drone_{i}", "idx": i, "cfg": dataclasses.asdict(cfg), "query": query,
                  "cells": district.cells, "base": district.base, "battery": batteries[i], "junctions": junctions,
                  "radio_range": None if not math.isfinite(radio) else radio, "loss": args.pkt_loss,
                  "delay": list(args.delay), "seed": args.seed, "mqtt_host": "localhost", "mqtt_port": 1883}
                 for i in range(args.drones)]
        self.agents = [ProcAgent(sp, ctx) for sp in specs]
        print(f"[swarm] {len(self.agents)} drone processes started: " + ", ".join(str(a.proc.pid) for a in self.agents))

    def __iter__(self):
        return iter(self.agents)

    def __len__(self):
        return len(self.agents)

    def step(self, t, dt):
        if self.multiprocess:
            for i, a in enumerate(self.agents):                 # all drones think in parallel...
                a.send_step(t, dt, self.pending_obs[i])
                self.pending_obs[i] = None
            for a in self.agents:                               # ...then the simulator waits for all
                a.collect()
        else:
            for a in self.agents:
                a.think(t)
            for a in self.agents:
                a.move(dt)

    def observe(self, i, t, dets, reader, need_plates):
        """Give drone i its detections (and plate reads if it is scanning)."""
        a = self.agents[i]
        if self.multiprocess:                                   # send the drone only its own sensor data
            rd = reader.for_drone(a.true_pose()) if (need_plates and wants_plates(a)) else None
            self.pending_obs[i] = {"t": t, "dets": [dict(d, plate_read=rd(d) if rd else None) for d in dets]}
        else:
            a.perceive(t, dets, reader.for_drone(a.true_pose()) if need_plates else None)

    def tracker(self):
        return next((a for a in self.agents if a.state == "TRACK"), None)

    def stop(self):
        for a in self.agents:
            if hasattr(a, "stop"):
                a.stop()
            elif a.state != "DEAD":
                a.bus.close()
