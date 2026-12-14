"""Tunable parameters shared by every drone, and the names of the drone states."""
import math
from dataclasses import dataclass

# Every state a drone can be in (see agents/drone_agent.py for what each one means).
STATES = ("SEARCH", "VERIFY", "CONFIRM", "TRACK", "OVERWATCH", "REACQUIRE", "IDCHECK", "RTB", "CHARGING", "DEAD")

# Airborne drones that are free to take on a new job (they may bid in auctions).
AIRBORNE_SUPPORT = ("SEARCH", "OVERWATCH", "REACQUIRE")

# States in which the drone is on (or flying back to) the ground: no camera, no bidding.
GROUNDED = ("DEAD", "RTB", "CHARGING")


@dataclass
class SwarmConfig:
    # --- altitudes (m)
    search_alt: float = 40.0
    confirm_alt: float = 25.0      # appearance-only confirmation (when plate_check is off)
    scan_alt: float = 12.0         # plate-reading altitude
    track_alt: float = 35.0
    overwatch_alt: float = 50.0
    overwatch_radius: float = 60.0
    # --- motion
    speed: float = 15.0            # m/s horizontal
    climb: float = 5.0             # m/s vertical
    scan_climb: float = 8.0        # m/s vertical speed for pop-down plate scans (less time exposed)
    # --- search
    cell: float = 60.0             # max search-cell size (m); fits the camera footprint at search_alt
    # --- perception / association
    thr: float = 0.5               # appearance score to report a candidate
    track_thr: float = 0.3         # appearance score to keep following
    gate: float = 20.0             # max distance (m) to associate a detection with a known car
    # --- verification
    votes_needed: int = 2
    plate_check: bool = True       # verify candidates by reading the plate up close
    plate_reads: int = 3           # consistent reads needed
    confirm_window: float = 10.0   # s on station without seeing the candidate -> REJECT
    confirm_timeout: float = 60.0
    verify_lost: float = 8.0
    reject_track: float = 25.0     # s a cleared car stays ignored (its position is extrapolated)
    reverify_cooldown: float = 20.0
    check_hold: float = 20.0       # s a peer's CHECKING claim on a car is respected
    # --- tracking
    track_lost: float = 3.0
    tracker_silent: float = 4.0
    track_pub: float = 0.5         # s between TRACK messages
    # --- communication
    auction_window: float = 0.6
    hb_period: float = 1.0
    hb_timeout: float = 3.5
    radio_range: float = math.inf  # used only for relay planning (the radio itself is simulated by the bus)
    relay_margin: float = 0.75
    intercept: bool = True
    # --- energy
    battery_drain: float = 0.25    # % per s in flight
    battery_handoff: float = 30.0  # tracker auctions its job below this
    battery_rtb: float = 18.0
    charge_rate: float = 2.0       # % per s on the pad
    relaunch_at: float = 95.0
    # --- sensors
    gps_sigma: float = 0.0         # m, std of GPS position error (random walk)
    gps_tau: float = 30.0          # s, correlation time of the GPS error
    ground_z: float = 0.0
    width: int = 640
    height: int = 480
    fov: float = 90.0
