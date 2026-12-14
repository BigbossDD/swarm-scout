"""
One SwarmScout drone as an independent OS process (used by run_swarm.py --multiprocess).
mission/swarm.py starts one ProcAgent per drone; this module is all a drone process imports.

The process holds ONE DroneAgent, its own MQTT connection (wrapped in the simulated radio)
and nothing else: no simulator, no GPU, no other drone's memory. Each simulation step the
simulator sends it only what its own sensors produced (its detections and any plate reads),
plus the clock; the drone perceives, communicates with peers over MQTT, decides, moves, and
replies with its new state. Peers are reached only through the network.
"""
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.drone_agent import DroneAgent, SwarmConfig  # noqa: E402
from comms import MqttBus, RadioClient  # noqa: E402


def drone_main(spec, conn):
    """Entry point of a drone process. spec: plain dict; conn: duplex Pipe to the simulator."""
    try:
        cfg = SwarmConfig(**spec["cfg"])
        clock = [0.0]
        agent = DroneAgent(spec["id"], spec["idx"], None, cfg, spec["query"], [tuple(c) for c in spec["cells"]],
                           tuple(spec["base"]), spec["battery"], junctions=[tuple(j) for j in spec["junctions"]])
        radio = spec["radio_range"] if spec["radio_range"] is not None else math.inf
        agent.bus = RadioClient(MqttBus(spec["mqtt_host"], spec["mqtt_port"]).client(agent.id),
                                lambda: agent.true_pose()[:2], radio, loss=spec["loss"],
                                delay=tuple(spec["delay"]), now_fn=lambda: clock[0], seed=spec["seed"])
        plate_reader = lambda det: det.get("plate_read")
        conn.send({"ready": True, "snap": agent.snapshot()})
        while True:
            msg = conn.recv()
            cmd = msg["cmd"]
            if cmd == "step":
                if agent.state != "DEAD":
                    obs = msg.get("obs")
                    if obs is not None:                        # what my camera saw last step
                        clock[0] = obs["t"]
                        agent.perceive(obs["t"], obs["dets"], plate_reader)
                    clock[0] = msg["t"]
                    agent.think(msg["t"])
                    agent.move(msg["dt"])
                conn.send(agent.snapshot())
            elif cmd == "kill":
                agent.kill()
                conn.send(agent.snapshot())
            elif cmd == "stop":
                if agent.state != "DEAD":
                    agent.bus.close()
                conn.send({"stopped": True})
                break
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        try:
            conn.send({"error": traceback.format_exc()})
        except Exception:
            pass


class _BusStats:
    def __init__(self, proxy):
        self.proxy = proxy

    @property
    def stats(self):
        return {"relayed": self.proxy.relayed}

    def close(self):
        pass


class ProcAgent:
    """Simulator-side handle of a drone process. Mirrors the DroneAgent attributes the runner uses."""
    def __init__(self, spec, ctx, timeout=10.0):
        self.timeout = timeout
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=drone_main, args=(spec, child), daemon=True, name=spec["id"])
        self.proc.start()
        self.bus = _BusStats(self)
        first = self._recv()
        self._apply(first["snap"])

    def _recv(self):
        if not self.conn.poll(self.timeout):
            raise RuntimeError(f"{getattr(self, 'id', 'drone')} process did not answer")
        msg = self.conn.recv()
        if "error" in msg:
            raise RuntimeError(f"drone process crashed:\n{msg['error']}")
        return msg

    def _apply(self, snap):
        self.__dict__.update(snap)
        self.searched = set(snap["searched"])

    # ---- lockstep step: send, then collect (so all drones think in parallel)
    def send_step(self, t, dt, obs):
        if self.proc.is_alive():
            self.conn.send({"cmd": "step", "t": t, "dt": dt, "obs": obs})
            self._pending = True

    def collect(self):
        if getattr(self, "_pending", False):
            self._pending = False
            self._apply(self._recv())

    # ---- same interface as DroneAgent
    def true_pose(self):
        return (self.x - self.gps_err[0], self.y - self.gps_err[1], self.z, self.yaw, self.pitch)

    def pose(self):
        return (self.x, self.y, self.z, self.yaw, self.pitch)

    def scan_target(self):
        return tuple(self.scan_target_pos) if self.scan_target_pos else None

    def kill(self):
        self.conn.send({"cmd": "kill"})
        self._apply(self._recv())

    def stop(self):
        try:
            if self.proc.is_alive():
                self.conn.send({"cmd": "stop"})
                self.conn.poll(3) and self.conn.recv()
        except Exception:
            pass
        self.proc.join(3)
        if self.proc.is_alive():
            self.proc.terminate()
