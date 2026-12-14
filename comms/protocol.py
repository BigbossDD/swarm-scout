"""
SwarmScout message bus (compatibility module: everything lives in the comms package).

Every drone has its OWN bus client and only learns about the world from its own camera
and from these messages.

  comms/messages.py   message types (TYPES) and which ones are too chatty to log (QUIET)
  comms/transport.py  LocalBus (in-process) and MqttBus (Mosquitto) - same interface
  comms/radio.py      RadioClient: range, packet loss, delay and multi-hop relay on top of a transport

    from comms import MqttBus, RadioClient
    radio = RadioClient(MqttBus().client("drone_0"), pos_fn, radio_range=150, loss=0.1, delay=(0.2, 1.0))
"""
from .messages import QUIET, TYPES  # noqa: F401
from .radio import RadioClient  # noqa: F401
from .transport import LocalBus, MqttBus  # noqa: F401

__all__ = ["TYPES", "QUIET", "LocalBus", "MqttBus", "RadioClient"]
