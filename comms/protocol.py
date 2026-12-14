"""
SwarmScout message bus.

Every drone has its OWN bus client and only learns about the world from its own camera
and from these messages. Interchangeable transports:

  MqttBus  - real network messaging through a Mosquitto broker (default, used in the demo)
  LocalBus - in-process, same interface (offline tests, or if no broker is running)

RadioClient wraps either one and simulates a short-range radio: a message is only heard
within `radio_range` metres of whoever transmitted it, and every drone re-broadcasts what
it hears (multi-hop relay, de-duplicated by message id) so the swarm forms a mesh.

Message = JSON dict: {"type", "from" (origin), "t" (sim s), "mid", "hops", "hop_pos", ...payload}
"""
import heapq
import json
import math
import queue
import random
import threading
from collections import deque

TYPES = {
    "HEARTBEAT":   "position, state, role, battery (1 Hz)",
    "CLAIM":       "drone claims a search cell",
    "CELL_DONE":   "drone finished searching a cell",
    "CANDIDATE":   "possible target seen (reporter then auctions the verification)",
    "CAND_UPDATE": "reporter's latest position / velocity of its candidate",
    "AUCTION":     "task for sale: verify a candidate or take over tracking",
    "BID":         "a drone's cost for an auctioned task",
    "AWARD":       "auction winner",
    "CONFIRM":     "plate read at close range matches the target",
    "REJECT":      "candidate cleared (plate mismatch / lost / unreadable)",
    "LOCK":        "target confirmed; names the tracker",
    "TRACK":       "tracker's target position / velocity (2 Hz)",
    "HANDOFF":     "tracker lost the target: everyone re-acquire",
    "CHECKING":    "I am plate-checking this car: others skip it",
}


class _Inbox:
    def __init__(self, me):
        self.me, self.q = me, queue.Queue()

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out


# --------------------------------------------------------------------------- in-process bus
class LocalBus:
    """In-process broker. Create ONE LocalBus and call .client(name) per drone."""
    def __init__(self):
        self._inboxes, self._lock, self.count = [], threading.Lock(), 0

    def client(self, name):
        c = _LocalClient(self, name)
        with self._lock:
            self._inboxes.append(c.inbox)
        return c

    def _deliver(self, msg):
        with self._lock:
            self.count += 1
            for ib in self._inboxes:
                if ib.me != msg.get("relay", msg["from"]) and ib.me != msg["from"]:
                    ib.q.put(msg)


class _LocalClient:
    def __init__(self, bus, name):
        self.bus, self.name, self.inbox, self.alive = bus, name, _Inbox(name), True

    def publish_raw(self, msg):
        if self.alive:
            self.bus._deliver(msg)

    def publish(self, mtype, t, **payload):
        self.publish_raw({"type": mtype, "from": self.name, "t": t, **payload})

    def receive(self):
        return self.inbox.drain() if self.alive else []

    def close(self):
        self.alive = False


# --------------------------------------------------------------------------- MQTT bus
class MqttBus:
    """Factory for MQTT clients (one per drone) on a Mosquitto broker."""
    def __init__(self, host="localhost", port=1883):
        self.host, self.port = host, port

    def client(self, name):
        return _MqttClient(self.host, self.port, name)


class _MqttClient:
    def __init__(self, host, port, name):
        import paho.mqtt.client as mqtt
        self.name, self.inbox, self.alive = name, _Inbox(name), True
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"swarmscout_{name}")
        self.c.on_message = self._on_message
        self.c.connect(host, port, keepalive=30)
        self.c.subscribe("swarm/#", qos=0)
        self.c.loop_start()

    def _on_message(self, client, userdata, m):
        try:
            msg = json.loads(m.payload)
        except ValueError:
            return
        if msg.get("from") != self.name and msg.get("relay") != self.name:
            self.inbox.q.put(msg)

    def publish_raw(self, msg):
        if self.alive:
            self.c.publish(f"swarm/{msg['type']}", json.dumps(msg), qos=0)

    def publish(self, mtype, t, **payload):
        self.publish_raw({"type": mtype, "from": self.name, "t": t, **payload})

    def receive(self):
        return self.inbox.drain() if self.alive else []

    def close(self):
        self.alive = False
        self.c.loop_stop()
        self.c.disconnect()


# --------------------------------------------------------------------------- short-range radio
class RadioClient:
    """
    Wraps a bus client with a simulated radio.
      radio_range : metres a transmission carries (math.inf = no limit, no relaying)
      pos_fn      : returns this node's current (x, y)
      relay       : whether this node re-broadcasts what it hears (drones yes, ground no)
      max_hops    : relay limit per message
      loss        : probability a transmission is not received (per receiver, per hop)
      delay       : (min, max) seconds added before a received message is processed
      now_fn      : returns the simulation clock (needed for delay)
    """
    def __init__(self, inner, pos_fn, radio_range=math.inf, relay=True, max_hops=4,
                 loss=0.0, delay=(0.0, 0.0), now_fn=None, seed=0):
        self.inner, self.name, self.pos_fn = inner, inner.name, pos_fn
        self.range, self.relay, self.max_hops = radio_range, relay, max_hops
        self.loss, self.delay, self.now_fn = loss, delay, now_fn
        self._rng = random.Random(sum(map(ord, self.name)) * 7919 + seed)
        self._pending, self._k = [], 0
        self._seen, self._seen_q, self._n = set(), deque(), 0
        self.stats = {"sent": 0, "heard": 0, "out_of_range": 0, "relayed": 0, "lost": 0}

    @property
    def alive(self):
        return self.inner.alive

    def _mark(self, mid):
        self._seen.add(mid); self._seen_q.append(mid)
        if len(self._seen_q) > 20000:
            self._seen.discard(self._seen_q.popleft())

    def publish(self, mtype, t, **payload):
        self._n += 1
        x, y = self.pos_fn()
        msg = {"type": mtype, "from": self.name, "t": t, "mid": f"{self.name}:{self._n}",
               "hops": 0, "hop_pos": [round(x, 1), round(y, 1)], **payload}
        self._mark(msg["mid"])
        self.stats["sent"] += 1
        self.inner.publish_raw(msg)

    def _arrivals(self):
        """Messages whose (simulated) delivery time has come."""
        incoming = self.inner.receive()
        if self.delay[1] <= 0 or self.now_fn is None:
            return incoming
        now = self.now_fn()
        for msg in incoming:
            self._k += 1
            heapq.heappush(self._pending, (now + self._rng.uniform(*self.delay), self._k, msg))
        out = []
        while self._pending and self._pending[0][0] <= now:
            out.append(heapq.heappop(self._pending)[2])
        return out

    def receive(self):
        out = []
        me = self.pos_fn()
        for msg in self._arrivals():
            mid = msg.get("mid")
            if mid is None:
                out.append(msg); continue
            if mid in self._seen:
                continue
            hp = msg.get("hop_pos")
            if hp is not None and math.hypot(hp[0] - me[0], hp[1] - me[1]) > self.range:
                self.stats["out_of_range"] += 1          # not heard (a relayed copy may still arrive)
                continue
            if self.loss > 0 and self._rng.random() < self.loss:
                self.stats["lost"] += 1                  # packet lost (a relayed copy may still arrive)
                continue
            self._mark(mid)
            self.stats["heard"] += 1
            out.append(msg)
            if self.relay and math.isfinite(self.range) and msg.get("hops", 0) < self.max_hops:
                fwd = dict(msg, hops=msg.get("hops", 0) + 1, hop_pos=[round(me[0], 1), round(me[1], 1)],
                           relay=self.name)
                self.stats["relayed"] += 1
                self.inner.publish_raw(fwd)
        return out

    def close(self):
        self.inner.close()
