"""The search district and its grid of cells (pure geometry, no simulator needed)."""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class District:
    lo: tuple          # map bounds (x, y) - the whole drivable area plus 10 m
    hi: tuple
    dlo: tuple         # district bounds: map bounds inset by the margin
    dhi: tuple
    cells: list        # centre (x, y) of every search cell
    cell_size: tuple   # (sx, sy) m
    nx: int
    ny: int
    base: tuple        # ground station + charging pads (a corner of the map)

    def contains(self, p):
        return self.dlo[0] <= p[0] <= self.dhi[0] and self.dlo[1] <= p[1] <= self.dhi[1]

    def describe(self):
        return f"{len(self.cells)} cells ({self.nx}x{self.ny}, {self.cell_size[0]:.0f}x{self.cell_size[1]:.0f} m)"


def make_district(spawn_xy, margin, max_cell):
    """Bound the map by its spawn points, inset by `margin`, and tile it EXACTLY with
    nx x ny cells no larger than `max_cell` (so the grid covers the district edge to edge)."""
    pts = np.asarray(spawn_xy, float)
    lo, hi = pts.min(0) - 10, pts.max(0) + 10
    dlo, dhi = lo + margin, hi - margin
    nx = max(1, math.ceil((dhi[0] - dlo[0]) / max_cell))
    ny = max(1, math.ceil((dhi[1] - dlo[1]) / max_cell))
    csize = ((dhi[0] - dlo[0]) / nx, (dhi[1] - dlo[1]) / ny)
    cells = [(float(dlo[0] + csize[0] * (i + 0.5)), float(dlo[1] + csize[1] * (j + 0.5)))
             for i in range(nx) for j in range(ny)]
    return District(lo=lo, hi=hi, dlo=dlo, dhi=dhi, cells=cells, cell_size=csize, nx=nx, ny=ny,
                    base=(float(lo[0]), float(lo[1])))
