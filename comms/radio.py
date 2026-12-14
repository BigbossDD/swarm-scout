"""Simulated short-range radio on top of any transport (comms/transport.py).

A message is only heard within radio_range metres of whoever transmitted it, may be lost or
delayed, and every drone re-broadcasts what it hears (multi-hop relay, de-duplicated by
message id) so the swarm forms a mesh.
"""
import heapq
import math
import random
from collections import deque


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
