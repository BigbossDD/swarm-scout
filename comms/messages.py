"""SwarmScout message types.

Message = JSON dict: {"type", "from" (origin), "t" (sim s), "mid", "hops", "hop_pos", ...payload}
Each type is handled on the drone side by DroneAgent._on_<TYPE> (agents/handlers.py).
"""

TYPES = {
    "HEARTBEAT":   "position, state, role, battery (1 Hz)",
    "CLAIM":       "drone claims a search cell",
    "CELL_DONE":   "drone finished searching a cell",
    "CANDIDATE":   "possible target seen (reporter then auctions the verification)",
    "CAND_UPDATE": "reporter's latest position / velocity of its candidate",
    "AUCTION":     "task for sale: verify a candidate or take over tracking",
    "BID":         "a drone's cost for an auctioned task",
    "AWARD":       "auction winner",
    "CONFIRM":     "plate read at close range matches the target",
    "REJECT":      "candidate cleared (plate mismatch / lost / unreadable)",
    "LOCK":        "target confirmed; names the tracker",
    "TRACK":       "tracker's target position / velocity (2 Hz)",
    "HANDOFF":     "tracker lost the target: everyone re-acquire",
    "CHECKING":    "I am plate-checking this car: others skip it",
}

# Types too frequent to print in the mission log (still written to events.jsonl).
QUIET = ("HEARTBEAT", "CLAIM", "CELL_DONE", "TRACK", "CAND_UPDATE", "BID", "AUCTION")
