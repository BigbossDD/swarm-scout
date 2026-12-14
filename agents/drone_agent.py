"""
DroneAgent - one autonomous SwarmScout drone.

Each agent has its own camera + perception, its own radio, and only knows what it sees
and what peers tell it (no shared memory, no central controller).

States
  SEARCH     sweep unclaimed grid cells at search altitude                       search.py
  VERIFY     reported a candidate; keeps it in view while a peer verifies it     verification.py
  CONFIRM    won the verify auction: descends to scan_alt, reads the plate,      verification.py
             climbs, reports
  TRACK      target locked; follows it and broadcasts its position              tracking.py
  OVERWATCH  supports the tracker in one of three roles:                         support.py
               relay      - holds a point on the base->target line to keep the radio chain up
               intercept  - waits over the junction the target is predicted to reach next
               ring       - holds a slot on a ring around the target
  REACQUIRE  target lost: search around its predicted position and next junctions tracking.py
  IDCHECK    re-acquired a look-alike: plate-check it before claiming the track  verification.py
  RTB        returning to its charging pad                                        energy.py
  CHARGING   on the pad; relaunches at relaunch_at %                              energy.py
  DEAD

Decentralized rules
  cells      nearest unsearched cell not claimed by a live peer; same cell -> lower id wins
  tasks      contract-net auctions (verify / handoff): bid = travel time + battery + role cost
  lock       reporter's sighting + a plate match read by a second drone at close range
  failures   a peer silent for hb_timeout is dead; its claims and roles are reassigned

The class is assembled from one mixin per concern (see agents/README section in the repo
README). The step skeleton - perceive / think / move - lives in core.py.
"""
from .auctions import AuctionMixin
from .config import AIRBORNE_SUPPORT, STATES, SwarmConfig  # noqa: F401  (re-exported)
from .core import AgentCore
from .energy import EnergyBehavior
from .estimation import EstimationMixin
from .handlers import MessageHandlers
from .search import SearchBehavior
from .support import SupportBehavior
from .tracking import TrackingBehavior
from .verification import VerificationBehavior


class DroneAgent(SearchBehavior, VerificationBehavior, TrackingBehavior, SupportBehavior, EnergyBehavior,
                 AuctionMixin, MessageHandlers, EstimationMixin, AgentCore):
    """A complete drone: behaviours first, AgentCore (state + step skeleton) last in the MRO."""


__all__ = ["DroneAgent", "SwarmConfig", "AIRBORNE_SUPPORT", "STATES"]
