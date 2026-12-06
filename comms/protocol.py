"""
SwarmScout message bus.

Every drone has its OWN bus client and only learns about the world from its own camera
and from these messages. Two interchangeable buses:

  MqttBus  - real network messaging through a Mosquitto broker (default, used in the demo)
  LocalBus - in-process, same interface (offline tests, or if no broker is running)

Message = JSON dict: {"type": ..., "from": "drone_0", "t": <sim seconds>, ...payload}
All messages go to topic  swarm/<type>.
"""
import json
import queue
import threading

TYPES = {
    "HEARTBEAT":    "position, state, battery (1 Hz)",
    "CLAIM":        "drone claims a search cell",
    "CELL_DONE":    "drone finished searching a cell",
    "CANDIDATE":    "possible target seen; names the peer asked to verify it",
    "CAND_UPDATE":  "reporter's latest position of its candidate",
    "CONFIRM":      "independent second sighting of a candidate",
    "REJECT":       "candidate failed verification",
    "LOCK":         "target confirmed by >= 2 drones; names the tracker",
    "TRACK":        "tracker's target position / velocity (2 Hz)",
    "HANDOFF":      "tracker hands the target to a peer (battery / lost)",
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
                if ib.me != msg["from"]:
                    ib.q.put(msg)


class _LocalClient:
    def __init__(self, bus, name):
        self.bus, self.name, self.inbox, self.alive = bus, name, _Inbox(name), True

    def publish(self, mtype, t, **payload):
        if self.alive:
            self.bus._deliver({"type": mtype, "from": self.name, "t": t, **payload})

    def receive(self):
        return self.inbox.drain() if self.alive else []

    def close(self):
        self.alive = False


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
        self.c.subscribe("swarm/#", qos=1)
        self.c.loop_start()

    def _on_message(self, client, userdata, m):
        try:
            msg = json.loads(m.payload)
        except ValueError:
            return
        if msg.get("from") != self.name:
            self.inbox.q.put(msg)

    def publish(self, mtype, t, **payload):
        if self.alive:
            msg = {"type": mtype, "from": self.name, "t": t, **payload}
            self.c.publish(f"swarm/{mtype}", json.dumps(msg), qos=1)

    def receive(self):
        return self.inbox.drain() if self.alive else []

    def close(self):
        self.alive = False
        self.c.loop_stop()
        self.c.disconnect()
