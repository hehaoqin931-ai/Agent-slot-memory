"""A public scan lists openings clockwise from the current facing direction."""
from typing import NamedTuple

DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
MOVES = ('FORWARD', 'RIGHT', 'BACK', 'LEFT')


class View(NamedTuple):
    cue: str
    exits: str
    action: str  # Turn then advance one room, arriving at this view.
