"""Command-line options of a mission (sim/run_swarm.py). Every option is documented with --help."""
import argparse


def build_parser(color_choices=None):
    ap = argparse.ArgumentParser(description="SwarmScout mission in CARLA")
    g = ap.add_argument_group("swarm")
    g.add_argument("--drones", type=int, default=4)
    g.add_argument("--votes", type=int, default=2)
    g.add_argument("--speed", type=float, default=15.0)
    g.add_argument("--battery", default="", help="start battery per drone, e.g. 100,100,100,40")
    g.add_argument("--drain", type=float, default=0.25)
    g.add_argument("--charge-rate", type=float, default=2.0)
    g.add_argument("--no-plate", action="store_true", help="verify by appearance only (ablation)")
    g.add_argument("--no-intercept", action="store_true", help="disable junction interception (ablation)")
    g.add_argument("--bus", choices=["mqtt", "local"], default="mqtt")
    g.add_argument("--multiprocess", action="store_true",
                   help="run every drone as its own OS process (talks to peers only over MQTT)")
    g = ap.add_argument_group("target and world")
    g.add_argument("--make", default="toyota")
    g.add_argument("--color", default="white", choices=color_choices)
    g.add_argument("--type", default="car")
    g.add_argument("--vehicles", type=int, default=60)
    g.add_argument("--twins", type=int, default=3, help="identical decoys (same model + color as the target)")
    g.add_argument("--no-evasive", action="store_true", help="target drives normally")
    g.add_argument("--seed", type=int, default=7)
    g = ap.add_argument_group("simulation")
    g.add_argument("--duration", type=float, default=300)
    g.add_argument("--after-lock", type=float, default=0, help="stop this many s after the lock (0 = off)")
    g.add_argument("--dt", type=float, default=0.1)
    g.add_argument("--every", type=int, default=2, help="run perception / display every N ticks")
    g.add_argument("--kill", default="", help="failure injection: 'tracker+20' or 'drone_2@60'")
    g.add_argument("--det", default="det_B.pt")
    g.add_argument("--attr", default="attr_best.pt")
    g.add_argument("--width", type=int, default=640)
    g.add_argument("--height", type=int, default=480)
    g.add_argument("--fov", type=float, default=90.0)
    g = ap.add_argument_group("mission rules")
    g.add_argument("--deadline", type=float, default=360, help="s to achieve the handover")
    g.add_argument("--handover", type=float, default=60, help="s of continuous correct track needed")
    g.add_argument("--district-margin", type=float, default=15, help="m the district is inset from the map edge")
    g.add_argument("--keep-running", action="store_true", help="don't stop at SUCCESS / FAIL")
    g = ap.add_argument_group("realism")
    g.add_argument("--ideal", action="store_true", help="turn off all noise, loss, dropouts and threats")
    g.add_argument("--radio-range", type=float, default=0, help="metres; 0 = unlimited")
    g.add_argument("--plate-range", type=float, default=18.0, help="max slant distance to read a plate (m)")
    g.add_argument("--gps-noise", type=float, default=2.0, help="m (std) GPS error per drone")
    g.add_argument("--pkt-loss", type=float, default=0.10)
    g.add_argument("--delay", type=float, nargs=2, default=[0.2, 1.0], help="radio delay range in s")
    g.add_argument("--dropout-rate", type=float, default=0.5, help="camera dropouts per drone per minute")
    g.add_argument("--shoot-rate", type=float, default=0.03, help="per-second chance a low, close drone is brought down")
    g.add_argument("--no-escalate", action="store_true", help="suspect does not get more aggressive over time")
    g.add_argument("--weather-start", default="ClearNoon")
    g.add_argument("--weather-end", default="HardRainSunset")
    g.add_argument("--weather-at", type=float, default=150, help="s when the weather starts changing (<0 = never)")
    g.add_argument("--weather-ramp", type=float, default=40)
    g = ap.add_argument_group("display and output")
    g.add_argument("--headless", action="store_true")
    g.add_argument("--record", action="store_true", help="save the screen to mission.mp4")
    g.add_argument("--show-gt", action="store_true")
    g.add_argument("--no-spectator", action="store_true", help="disable the director's camera (saves GPU)")
    g.add_argument("--view", choices=["DRONES", "CHASE", "OVERVIEW"], default="DRONES", help="starting view")
    g.add_argument("--out", default="")
    return ap


def apply_presets(a):
    """--ideal switches every realism factor off."""
    if a.ideal:
        a.gps_noise, a.pkt_loss, a.delay, a.dropout_rate, a.shoot_rate = 0.0, 0.0, [0.0, 0.0], 0.0, 0.0
        a.weather_at, a.no_escalate = -1, True
    return a


def parse_args(argv=None, color_choices=None):
    return apply_presets(build_parser(color_choices).parse_args(argv))
