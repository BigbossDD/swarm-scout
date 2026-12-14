"""Mission outputs written while the mission runs.

    log.txt        human-readable timeline (one line per notable event; scripts/make_demo.py reads it)
    events.jsonl   every radio message the ground station heard, one JSON object per line
"""


class MissionLog:
    def __init__(self, out, echo=True):
        self.events = []                                   # the same lines, for the on-screen event list
        self.echo = echo
        self._txt = open(out / "log.txt", "w")
        self.jsonl = open(out / "events.jsonl", "w")

    def __call__(self, line):
        self.events.append(line)
        if self.echo:
            print(line)
        self._txt.write(line + "\n"); self._txt.flush()

    def close(self):
        self.jsonl.close()
        self._txt.close()
