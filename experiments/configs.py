"""The experiment configurations: each changes one thing against the full system."""

# name: (description, extra args). Everything else = the default realistic mission
# (plates, 3 twins, evasive suspect, GPS noise, 10 % packet loss, dropouts, shoot-down risk,
#  weather change, 6 min deadline, 60 s handover).
CONFIGS = {
    "full":         ("Full system, realistic conditions (4 drones, plates)", []),
    "no_plate":     ("Appearance-only verification (no plate check)", ["--no-plate"]),
    "drones_2":     ("2 drones", ["--drones", "2"]),
    "drones_1":     ("1 drone", ["--drones", "1"]),
    "ideal":        ("Ideal conditions (no noise, loss, dropouts, threats, weather)", ["--ideal"]),
    "radio_150":    ("Short radio range 150 m (relays + gossip)", ["--radio-range", "150"]),
    "no_intercept": ("No junction interception", ["--no-intercept"]),
    "kill_tracker": ("Tracker destroyed 20 s after lock", ["--kill", "tracker+20"]),
}
ORDER = list(CONFIGS)

# (configuration, baseline) pairs tested for a difference in mission success (Fisher's exact test).
COMPARISONS = [("no_plate", "full"), ("drones_2", "full"), ("drones_1", "full"), ("ideal", "full"),
               ("radio_150", "full"), ("no_intercept", "full"), ("kill_tracker", "full")]
