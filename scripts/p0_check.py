"""Phase 0 check: CARLA connection + MQTT round-trip.
Run with CARLA server and Mosquitto running:
    python scripts\\p0_check.py
"""
import sys
import threading

import carla
import paho.mqtt.client as mqtt

CARLA_HOST, CARLA_PORT = "localhost", 2000
MQTT_HOST, MQTT_PORT = "localhost", 1883
TOPIC = "swarm/test"


def check_carla() -> bool:
    try:
        client = carla.Client(CARLA_HOST, CARLA_PORT)
        client.set_timeout(10.0)
        world = client.get_world()
        print(f"[CARLA] OK   server={client.get_server_version()} "
              f"client={client.get_client_version()} map={world.get_map().name}")
        return True
    except Exception as e:
        print(f"[CARLA] FAIL {e}")
        return False


def check_mqtt() -> bool:
    got = threading.Event()

    def on_connect(c, userdata, flags, reason_code, properties):
        c.subscribe(TOPIC)

    def on_subscribe(c, userdata, mid, reason_codes, properties):
        c.publish(TOPIC, "HEARTBEAT drone_0")

    def on_message(c, userdata, msg):
        print(f"[MQTT]  OK   received '{msg.payload.decode()}' on {msg.topic}")
        got.set()

    try:
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="p0_check")
        c.on_connect, c.on_subscribe, c.on_message = on_connect, on_subscribe, on_message
        c.connect(MQTT_HOST, MQTT_PORT, 60)
        c.loop_start()
        ok = got.wait(5)
        c.loop_stop()
        c.disconnect()
        if not ok:
            print("[MQTT]  FAIL no message within 5s")
        return ok
    except Exception as e:
        print(f"[MQTT]  FAIL {e}")
        return False


if __name__ == "__main__":
    results = [check_carla(), check_mqtt()]
    print("\nPhase 0:", "PASS" if all(results) else "FAIL")
    sys.exit(0 if all(results) else 1)
