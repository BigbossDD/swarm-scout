# SwarmScout

**A decentralized swarm of camera drones that finds, verifies and tracks one specific car in a city with no surveillance cameras.**

<!-- Demo GIF: run scripts/make_demo.py on a recorded mission and copy demo_gif.gif to docs/demo.gif -->
![SwarmScout demo](docs/demo.gif)

SwarmScout is a simulated swarm of autonomous drones. The drones split a district between them and search it with onboard computer vision. They verify look-alike cars by reading their plates up close, lock on to the target, and keep it in sight while streaming its position to a ground team. They do all this under GPS noise, packet loss, camera dropouts, bad weather and a suspect who fights back. There is **no central controller**: every drone perceives and decides for itself, and they coordinate only through radio messages.

> Built and evaluated in the [CARLA](https://carla.org) urban driving simulator. Computer Vision course project, Princess Sumaya University for Technology (PSUT), Fall 2026.

---

## The problem

> *Police receive reports that a highly dangerous, unstable suspect has hijacked a car, possibly with hostages inside, somewhere in a district of the city. Sealing off the district risks provoking him. No helicopter is available, and the district has no surveillance cameras. The car must be found quickly and quietly, and handed over to the tactical team before time runs out.*

| Option | Why it falls short |
|---|---|
| Ground units | Slow, visible, can escalate the situation |
| Fixed CCTV | Often missing, especially in older districts |
| Helicopter | Expensive, loud, not always available |
| **A single drone** | Sees a small patch at a time, is fooled by look-alike cars, and loses the target behind buildings |

## The idea: a swarm that sees together

- **Search together:** the district is cut into cells, and drones claim them so no area is searched twice.
- **Verify before acting:** a sighting is only a *candidate*. Another drone wins an auction to check it, drops low, reads the plate, climbs back and reports. Identical decoy cars are rejected.
- **Never lose it:** one drone tracks the target while the others act as radio relays, wait at the junctions the car is heading for, or hold a ring around it. If the tracker loses sight, runs low on battery or is destroyed, a peer takes over.
- **No single point of failure:** there is no leader. Drones that drop out are noticed through missing heartbeats, and their work is redistributed.

## How it works

```mermaid
flowchart LR
    subgraph Drone["Each drone (x4): own process, own camera, own decisions"]
        CAM["Camera"] --> DET["YOLO11n<br/>vehicle detector"]
        DET --> ATTR["ResNet18<br/>make · color · type"]
        ATTR --> SCORE["Target score<br/>P(make) x P(color) x P(type)"]
        SCORE --> FSM["State machine<br/>SEARCH → VERIFY / CONFIRM (plate scan)<br/>→ TRACK / OVERWATCH / REACQUIRE"]
    end
    FSM <-->|"short-range radio over MQTT<br/>(range, loss, delay, relays)"| BUS(("Mesh"))
    BUS --> GS["Ground station<br/>map · countdown · handover"]
```

**Perception (every drone)**
1. **YOLO11n** finds all vehicles in the aerial frame.
2. A **ResNet18** with three heads predicts each vehicle's **make, color and body type**.
3. Each vehicle gets a target score, e.g. *P(Toyota) × P(white) × P(car)*. A score of 0.5 or more makes it a candidate.
4. **About 23 ms per frame** on a laptop RTX 3050, with the simulator running.

**Coordination (between drones)**

| Message | Purpose |
|---|---|
| `HEARTBEAT` | Position, state, role and battery. Also gossips the latest target position, so news spreads to drones that were out of range |
| `CLAIM` / `CELL_DONE` | Decentralized split of search cells |
| `CANDIDATE` → `AUCTION` / `BID` / `AWARD` | The cheapest drone wins the verification job; cost = travel time, battery and current role |
| `CHECKING` | "I'm plate-checking this car", so others skip it |
| `CONFIRM` / `REJECT` | Plate match, or the car is cleared (decoy) |
| `LOCK` / `TRACK` | Target confirmed, then live position and velocity |
| `HANDOFF` | Tracker lost the target or is low on battery |

**Behaviors**
- **Plate scan:** the drone pops down to 12 m, needs 3 consistent reads, then climbs. Low drones risk being noticed or brought down.
- **Swap detection:** if a twin passes close to the tracked car, the tracker re-reads the plate and recovers if the track swapped.
- **Re-acquire:** a spiral search covering where the car could have got to, plus interceptors at the predicted next junctions.
- **Support roles:** *relay* (keeps the radio chain to base alive), *intercept* (waits at the next junction), *ring*.
- **Batteries:** low-battery drones auction their job, return to the pad, recharge and relaunch.

## The mission

Each run is a full mission with clear rules: the swarm has **6 minutes** to give the tactical team a **handover**, meaning a correct, live target position held for **60 s**. It **fails** if the deadline passes, or if the suspect leaves the district before the swarm locks on.

**Realistic conditions (all on by default):**
- **The world:** 3 identical twins of the target car. An evasive suspect who speeds up when he notices low drones and gets more aggressive over time. Weather that turns from clear noon to heavy rain at sunset.
- **The suspect fights back:** a drone that stays low and close has a chance per second of being brought down.
- **Sensors:** ±2 m GPS drift per drone, and random camera dropouts.
- **Radio:** 10% packet loss and 0.2–1 s delay.

## Results

### Perception
| Model | Result |
|---|---|
| Vehicle detector (YOLO11n, synthetic test set) | mAP@50 **0.81** |
| Attribute classifier on **unseen cars** | macro-F1: make **0.88**, color **0.79**, type **0.94** |
| Live pipeline on an RTX 3050 laptop | **23 ms / frame** (p95), with CARLA running |

### Mission experiments (CARLA, realistic conditions, 7–15 random seeds per configuration)

| Configuration | Mission success (95% CI) | Median time to success | Correct first lock | Time on target | Median re-acquire |
|---|---|---|---|---|---|
| **Full system** (4 drones, plate check) | **13/15** (62–96%) | 100 s | 14/14 | 0.89 | 8.4 s |
| Appearance only (no plate check) | 2/8 (7–59%) | 162 s | **0/8** | 0.17 | n/a |
| 2 drones | 11/14 (52–92%) | 143 s | 13/13 | 0.74 | 56.5 s |
| 1 drone | 8/14 (33–79%) | 89 s | 11/11 | 0.72 | n/a |
| Ideal conditions (no noise, loss, threats, weather) | 8/8 (68–100%) | 81 s | 8/8 | 0.99 | 3.9 s |
| Short radio range (150 m) | 7/7 (65–100%) | 107 s | 7/7 | 0.90 | 15.6 s |
| No junction interception | 6/7 (49–97%) | 88 s | 6/6 | 0.96 | n/a |
| Tracker destroyed 20 s after lock | 10/14 (45–88%) | 156 s | 12/13 | 0.65 | 36.4 s |

*5 runs where CARLA removed the target car after a crash were excluded.*

**Key findings**
1. **Close-range plate verification is what makes the swarm reliable.** Without it, the swarm locked onto a twin in every run (0/8 correct first locks) and the mission success rate fell from 87% to 25% (Fisher's exact test, p ≈ 0.003).
2. **More drones mainly buy resilience.** Every swarm size finds the target in a similar time (median lock about 30 s). But after losing it, 4 drones re-acquire in **8 s**, against **57 s** for 2. Mission success rises from 57% (1 drone) to 79% (2) to 87% (4), a trend (p ≈ 0.09 for 4 vs 1) that more runs would firm up.
3. **Realism costs time, not the mission.** Ideal and realistic conditions both succeed reliably. Noise, packet loss and threats slow the handover from 81 s to 100 s and reduce time on target from 0.99 to 0.89.
4. **Losing the tracker is the hardest case.** A peer takes over, but re-acquisition takes about 36 s, and the mission still succeeds 71% of the time.

### A lesson learned: shortcut learning
The first attribute classifier scored a near-perfect 0.97 on its test set, then **failed live**: it could not recognize a white Toyota at all. An altitude sweep revealed why. The dataset contained only **89 distinct cars**, and all of them appeared in both training and test, so the model had memorized individual cars (including their paint) instead of learning makes.

Dataset v2 respawns all traffic every 150 frames (about **6,000 distinct cars**) and splits train, val and test **by episode**, so test cars are never seen in training. The honest score is lower (0.87 mean F1), but live make recognition went from **0% to 95%** on new cars.

## Datasets

| Dataset | Used for |
|---|---|
| **SwarmScout-Synth v2** (ours) | 9,000 aerial frames and 79,000 labeled vehicle crops from CARLA, 15–80 m altitude, 7 weather conditions, instance-disjoint splits |
| [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset) | Real drone images; real-world detector baseline and sim-to-real check |

## Repository layout

```
sim/run_swarm.py       mission runner (CARLA, perception, ground station, displays, recording)
sim/drone_proc.py      one drone as its own OS process (--multiprocess)
sim/spectator.py       director's view: chase cam / cinematic overview with overlays
sim/generate_dataset*  synthetic dataset generators
agents/                DroneAgent (state machine, auctions, tracking) and camera geometry
comms/                 message bus: MQTT, in-process, simulated short-range radio
perception/            training notebook, classifier training, exported models
experiments/           batch experiment runner and aggregation (tables, plots, CIs)
scripts/make_demo.py   recorded mission -> captioned highlight video + GIF
tests/                 offline swarm tests and mock-simulator tests (no CARLA needed)
```

## Quick start

**Requirements:** an NVIDIA GPU (6 GB or more), CARLA 0.9.15, Python 3.10, and a Mosquitto MQTT broker.

```bash
python -m venv .venv && .venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install carla==0.9.15 ultralytics paho-mqtt opencv-python pandas matplotlib scipy

python tests/offline_swarm_test.py                       # swarm logic, no simulator needed

CarlaUE4.exe -RenderOffScreen -quality-level=Low         # start CARLA (Town10HD)
python sim/run_swarm.py --show-gt --record               # full mission, live view + recording
python sim/run_swarm.py --multiprocess                   # every drone as its own process
python sim/run_swarm.py --ideal                          # no noise / loss / threats / weather
python sim/run_swarm.py --kill tracker+20                # destroy the tracker 20 s after lock
python sim/run_swarm.py --radio-range 150                # short radio: relays + gossip

python experiments/run_experiments.py                    # all configurations x seeds (resumable)
python scripts/make_demo.py runs/swarm/<run>             # highlight video from a recorded run
```

**Live view keys:** `V` drones / chase / overview · `1`–`4` chase a drone · `A` auto-chase · `G` ground truth · `P` pause · `Q` quit

## Why this matters, and where it could go

The core idea is that **many cheap, cooperating eyes beat one expensive one**. A single drone is a camera on a stick. A swarm is a sensor network that reorganizes itself in flight: it spreads out to search, converges to verify, and closes ranks to follow.

- **Search and rescue:** finding missing hikers or flood survivors across terrain too large for ground teams.
- **Disaster response:** mapping blocked streets and spotting people or vehicles in the first hours, when networks are down.
- **Public safety with less force:** locating a fleeing vehicle *without* high-speed chases or lockdowns that put bystanders at risk.
- **Infrastructure and environment:** following wildfire fronts, inspecting pipelines, tracking illegal dumping or poaching.
- **Regional relevance:** Jordan and the wider region are investing heavily in unmanned systems, and swarm autonomy is where the field is heading.

## Responsible use

The capability that finds a lost child could also be misused for surveillance. Design choices made with that in mind:

- **No people recognition.** SwarmScout identifies vehicles only: no faces, no pedestrians.
- **Targeted plate checks.** A plate is read only on a car that already matches the description, compared against **one authorized target plate**, and never stored for other cars.
- **Verify before acting.** A second drone must confirm, which reduces the chance of acting on a wrong identification.
- **A human decides.** The swarm locates and reports; any intervention is decided by the tactical team.

## Limitations

- **Simulation only.** Drones fly kinematically, with no aerodynamics, wind or collision avoidance.
- **The plate reader is a simulated sensor.** It returns a car's plate within 18 m, at a 75% read rate. Real drone plate reading (angle, motion blur, resolution) is an open computer-vision problem we did not solve.
- **One synthetic city.** Models are trained on CARLA's car catalog, and the VisDrone check shows a large sim-to-real gap.
- **Simplified radio and threats.** Range is a circle, loss is random, and the suspect's reactions are simple rules.
- **Small samples.** Experiments use 7–15 seeds per configuration, so some differences are trends rather than proof.

## Acknowledgements

CARLA simulator (Dosovitskiy et al., CoRL 2017) · Ultralytics YOLO · VisDrone dataset · PyTorch / torchvision · Eclipse Mosquitto.
