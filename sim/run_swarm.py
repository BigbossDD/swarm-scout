"""
SwarmScout mission in CARLA (entry point; the code lives in the mission/ package).

N autonomous drones search the district for the target car, verify candidates by reading
the plate up close, lock and track it, and keep it in sight despite identical decoys, an
evasive driver, short-range radio and limited batteries. They talk only over (simulated) radio.

  python sim\\run_swarm.py                                  # full mission, live view
  python sim\\run_swarm.py --radio-range 150                # short radio: relays + gossip
  python sim\\run_swarm.py --kill tracker+20                # destroy the tracker 20 s after lock
  python sim\\run_swarm.py --battery 100,100,100,40 --drain 0.6   # handoff + charging rotation
  python sim\\run_swarm.py --no-plate --twins 3             # ablation: appearance only
  python sim\\run_swarm.py --headless --seed 3              # experiments
  python sim\\run_swarm.py --ideal                          # no noise / loss / dropouts / threats
  python sim\\run_swarm.py --multiprocess                   # each drone = separate process
  python sim\\run_swarm.py --help                           # every option, grouped

Mission rules: the tactical team needs a HANDOVER = a correct, live target position held for
--handover s (gaps <= 3 s tolerated) before --deadline. FAIL if the deadline passes or the suspect
leaves the district before the swarm locks on.

Keys: q quit, p pause, g ground-truth markers, v cycle view (drones / chase / overview),
      1-4 chase a drone, a auto-chase.
Outputs in runs\\swarm\\<time>\\ : summary.json, log.txt, events.jsonl, (mission.mp4)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "sim"):                 # repo packages + sim/drone_live.py (perception backend)
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def main(argv=None):
    from mission.runner import main as run     # imported here so --multiprocess drone processes stay light
    run(argv)


if __name__ == "__main__":
    main()
