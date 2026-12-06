# SwarmScout

**Cooperative multi-agent drone perception for rapid vehicle search in cities with no camera coverage.**

SwarmScout is a simulated swarm of autonomous drones. The drones split a city district between them, look for one specific vehicle using onboard computer vision, confirm it from two independent viewpoints, and then track it covertly while streaming its position to a ground team. There is no central controller: every drone decides for itself, and they coordinate only by exchanging messages.

> Built and evaluated entirely in the [CARLA](https://carla.org) urban driving simulator. Computer Vision course project, Princess Sumaya University for Technology (PSUT), Fall 2026.

---

## The problem

> *Police receive reports that a highly dangerous, unstable suspect has hijacked a car, possibly with hostages inside, somewhere in a district of the city. Sealing off the district risks provoking him. No helicopter is available, and the district has no surveillance cameras. The car must be found quickly and quietly.*

Finding **one moving vehicle** in a dense city is hard:

| Option | Why it falls short |
|---|---|
| Ground units | Slow, visible, can escalate the situation |
| Fixed CCTV | Often missing, especially in older or poorer districts |
| Helicopter | Expensive, loud, not always available |
| **A single drone** | Sees only a small patch at a time, is fooled by look-alike cars, and loses the target behind buildings |

## The idea: a swarm that sees together

Several small drones working together fix each weakness of a single drone:

- **Coverage:** the district is split into cells, and each drone claims its own. More drones means a faster search.
- **Reliability:** one drone's sighting is only a *candidate*. A second drone flies in, descends and checks it from a different angle. The swarm locks the target only when two drones agree.
- **Persistence:** the tracking drone follows the car while the rest of the swarm holds a ring around it. If the tracker loses sight, runs low on battery or is destroyed, a peer takes over within seconds.
- **No single point of failure:** there is no "leader" drone. If any drone drops out, the others re-split its work automatically.

## How it works

```mermaid
flowchart LR
    subgraph Drone["Each drone (x4), fully autonomous"]
        CAM["Camera"] --> DET["YOLO11n<br/>vehicle detector"]
        DET --> ATTR["ResNet18<br/>make · color · type"]
        ATTR --> SCORE["Target score<br/>P(make) x P(color) x P(type)"]
        SCORE --> FSM["State machine<br/>SEARCH → VERIFY / CONFIRM<br/>→ TRACK / OVERWATCH"]
    end
    FSM <-->|"MQTT messages"| BUS(("Message bus"))
    BUS --> GS["Ground station<br/>map · alerts · tactical report"]
```

**Perception, on every drone**
1. **Detector:** YOLO11n finds every vehicle in the aerial frame (car, van, truck, bus, motorcycle).
2. **Attribute classifier:** a ResNet18 with three heads predicts each vehicle's **make**, **color** and **body type**.
3. **Matching:** each vehicle gets a target score, e.g. *P(Toyota) × P(white) × P(car)*. A score of 0.5 or more flags a candidate.
4. **Speed:** the whole pipeline runs in **about 23 ms per frame on a laptop RTX 3050**, with the simulator running at the same time.

**Coordination, between drones**

| Message | Purpose |
|---|---|
| `HEARTBEAT` | Position, state and battery, once per second; silence means a drone is lost |
| `CLAIM` / `CELL_DONE` | Decentralized split of search cells (ties go to the lower drone ID) |
| `CANDIDATE` | "I may see the target here; nearest free drone, please verify" |
| `CONFIRM` / `REJECT` | Result of the second, lower look |
| `LOCK` | Two drones agree; names the tracker |
| `TRACK` | Live target position and velocity |
| `HANDOFF` | Tracker passes the target on (low battery or lost sight) |

## Results

### Perception
| Model | Result |
|---|---|
| Vehicle detector (YOLO11n, synthetic test set) | mAP@50 **0.81** |
| Attribute classifier on **unseen cars** | macro-F1: make **0.88**, color **0.79**, type **0.94** |
| Live pipeline on an RTX 3050 laptop | **23 ms / frame** (p95), with CARLA running |

### Why two drones beat one
In controlled tests with a look-alike decoy car (10 random runs each):

| Swarm | Correct lock | Time on target after lock |
|---|---|---|
| 1 drone, no confirmation | **6 / 10**, fooled by the decoy 4 times | 0.69 |
| 2 drones, two-view confirmation | **10 / 10** | 0.93 |
| 4 drones, two-view confirmation | **10 / 10** | 0.94 |

### Live missions in CARLA (4 drones)
| Scenario | Lock | Lock error | Time on target |
|---|---|---|---|
| Normal mission | 17 s | 0.6 m | **99.6 %** |
| Tracker destroyed 20 s after lock | 17 s | 0.7 m | 88–91 %, a peer took over about 5 s later |
| Target lost from view mid-track | — | — | Re-acquired by a peer in 0.4 s |

### A lesson learned: shortcut learning
The first attribute classifier scored a near-perfect 0.97 on its test set, then failed live: it could not recognize a white Toyota at all. An altitude sweep showed that the dataset contained only **89 distinct cars**, and all of them appeared in both training and test. The model had memorized individual cars, including their paint colors, instead of learning what a Toyota looks like.

Version 2 of the dataset respawns all traffic every 150 frames (about **6,000 distinct cars**) and splits train, val and test **by episode**, so test cars are never seen in training. The honest score is lower (0.87 mean F1), but the model now works on new cars in live missions.

## Datasets

| Dataset | Used for |
|---|---|
| **SwarmScout-Synth v2** (ours) | 9,000 aerial frames and 79,000 labeled vehicle crops, generated in CARLA at 15–80 m altitude across 7 weather conditions, with automatic labels |
| [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset) | Real drone images; used as the real-world detector comparison |

## Repository layout

```
sim/          CARLA data generation, single-drone tools, swarm mission runner
agents/       DroneAgent state machine and camera geometry
comms/        message bus (MQTT and in-process)
perception/   training notebook, classifier training, exported models
tests/        offline swarm tests (no simulator needed)
scripts/      dataset checks, benchmarks
```

## Quick start

**Requirements:** Windows or Linux, an NVIDIA GPU (6 GB or more), CARLA 0.9.15, Python 3.10, and a Mosquitto MQTT broker.

```bash
python -m venv .venv && .venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install carla==0.9.15 ultralytics paho-mqtt opencv-python pandas matplotlib

# 1. test the swarm logic without a simulator
python tests/offline_swarm_test.py

# 2. start CARLA, then run a full mission
CarlaUE4.exe -RenderOffScreen -quality-level=Low
python sim/run_swarm.py --show-gt --record

# failure injection
python sim/run_swarm.py --kill tracker+20                 # destroy the tracker 20 s after lock
python sim/run_swarm.py --battery 100,100,100,40          # force a low-battery handoff
```

## Why this matters, and where it could go

The core idea is that **many cheap, cooperating eyes are more capable than one expensive one**. A single drone is a camera on a stick. A swarm is a sensor network that can reorganize itself in flight: it spreads out to search, converges to verify, and closes ranks to follow. That shift, from one operated platform to an autonomous team, could change several fields:

- **Search and rescue:** finding missing hikers, flood survivors or a lost child across terrain far too large for ground teams, with the swarm narrowing in on candidates and confirming them before a team is sent.
- **Disaster response:** after earthquakes, mapping collapsed streets and spotting vehicles or people in the first critical hours, when roads are blocked and cell networks are down.
- **Public safety with less force:** locating a fleeing vehicle *without* high-speed chases or district lockdowns, which put bystanders at risk.
- **Infrastructure and environment:** following wildfire fronts, inspecting pipelines and power lines, or tracking illegal dumping and poaching over wide areas.
- **Regional relevance:** Jordan and the wider region are investing heavily in unmanned systems. Swarm autonomy, rather than single remote-piloted aircraft, is where the field is heading.

What makes it promising is the combination of the properties SwarmScout shows on a small scale: **graceful degradation** (losing a drone slows the mission, it doesn't end it), **built-in verification** (fewer false alarms means fewer wrong interventions) and **low unit cost**.

## Responsible use

The same capability that finds a lost child could be used for mass surveillance. If systems like this are ever deployed, they should be designed with that risk in mind:

- **Search for vehicles, not people.** SwarmScout deliberately identifies vehicles by make, color and type. It does no facial recognition and reads no license plates.
- **Keep a human in the loop.** The swarm locates and reports; any action is decided by people and accountable to them.
- **Limit missions and data.** Missions should be time-bounded, authorized for a specific incident, and should delete their data afterwards.
- **Verify before acting.** Two-drone confirmation exists precisely to reduce the chance of acting on a wrong identification.

## Limitations

- **Simulation only.** Real-world deployment would need flight dynamics, wind, radio limits and regulatory approval.
- **One synthetic city.** Models are trained on CARLA's car catalog. A real system would need real aerial data, and our VisDrone experiment shows a large sim-to-real gap.
- **Simple flight model.** Drones fly kinematically, with no collision avoidance between drones beyond different altitudes per role.
- **One target type.** A single target is described by make, color and type, so two identical cars can still be confused if they meet.

## Acknowledgements

CARLA simulator (Dosovitskiy et al., CoRL 2017) · Ultralytics YOLO · VisDrone dataset · PyTorch / torchvision.
