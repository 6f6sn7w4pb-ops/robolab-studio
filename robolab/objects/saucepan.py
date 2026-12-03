"""Saucepans (design 3.4, a held-out category): a frying pan made deeper, with a longer, flatter handle.

Built like the frying pan (a round wall of boxes standing on the table, a floor floating 1 mm above it, a straight
box handle), and grasped the same way, so the class only changes the ranges and where the handle leaves the wall:
its top is `handle_drop_m` below the rim, as on most real saucepans. Only the handle is asked for.
"""
from dataclasses import dataclass
import math
from typing import ClassVar

from .base import OBJECT_SEED, choose, draw, register
from .frying_pan import HANDLE_COLORS, FryingPan

POT_COLORS = {'steel': (.66, .68, .70), 'copper': (.72, .42, .26), 'black': (.13, .13, .14), 'red': (.66, .16, .13),
              'cream': (.88, .84, .74), 'blue': (.20, .34, .58)}


@register
@dataclass(frozen=True)
class Saucepan(FryingPan):
    category: ClassVar[str] = 'saucepan'
    diameter_m: float = .170
    wall_height_m: float = .090
    handle_length_m: float = .210
    handle_width_m: float = .028
    handle_height_m: float = .028
    handle_pitch_deg: float = 5.
    handle_drop_m: float = .010          # the handle's top is this far below the rim where it leaves the wall
    density: float = 1400.
    handle_density: float = 550.     # lighter than a frying pan's: the long handle keeps the centre of mass
                                     # within 0.76 of the radius of the pan's middle
    color: str = 'steel'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        def value(field, low, high, digits=4):
            return round(draw(seed, key, field, low, high), digits)
        return cls(diameter_m=value('diameter_m', .150, .200), wall_height_m=value('wall_height_m', .080, .100),
                   wall_m=value('wall_m', .003, .005), handle_length_m=value('handle_length_m', .180, .240),
                   handle_width_m=value('handle_width_m', .026, .030), handle_height_m=value('handle_height_m', .026, .030),
                   handle_pitch_deg=value('handle_pitch_deg', 2., 8., 1), handle_drop_m=value('handle_drop_m', .005, .020),
                   density=round(draw(seed, key, 'density', 1000., 1800.)),
                   handle_density=round(draw(seed, key, 'handle_density', 400., 700.)),
                   color=choose(seed, key, 'color', tuple(POT_COLORS)),
                   handle_color=choose(seed, key, 'handle_color', tuple(HANDLE_COLORS)))

    def handle_axis(self):
        pitch = math.radians(self.handle_pitch_deg)
        root = (self.diameter_m/2-self.wall_m/2, self.wall_height_m-self.handle_drop_m-self.handle_height_m/2)
        return root, (math.cos(pitch), math.sin(pitch))

    def rgba(self):
        return (*POT_COLORS[self.color], 1.)
