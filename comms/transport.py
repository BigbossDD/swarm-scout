"""Message transports with one interface: client(name) -> .publish(type, t, **payload),
.publish_raw(msg), .receive() -> [msg], .close(), .alive, .name

  LocalBus  - in-process (offline tests, or no broker running)
  MqttBus   - real network messaging through an MQTT broker (Mosquitto); one client per drone
"""
import json
import queue
import threading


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
