"""Dumbbells lying on the table (design 3.4, a held-out category): an octagonal grip between two octagonal weights.

Object frame: origin on the table under the middle of the grip, z up, the axis along x. The weights are shells
of eight face boxes closed by plugs at both ends; they rest on a face, so the dumbbell cannot roll, and hold the
grip clear of the table. The grip is an octagonal shell on the same axis whose ends run OVERLAP_M into the
weights. Only the grip ('handle') is asked for; the weights are part type 'other'.
"""
from dataclasses import dataclass
from typing import ClassVar

from .base import OBJECT_SEED, LabObject, choose, draw, register
from .shapes import octagon_plug, octagon_prism

WEIGHT_WALL_M = .005
GRIP_WALL_M = .003
PLUG_M = .005
OVERLAP_M = .004                       # the grip runs this far into each weight
WEIGHT_COLORS = {'black': (.12, .12, .13), 'grey': (.42, .44, .46), 'red': (.70, .14, .12), 'blue': (.16, .32, .66),
                 'purple': (.45, .25, .60), 'green': (.22, .55, .30), 'yellow': (.90, .74, .14)}
GRIP_COLORS = {'same': None, 'chrome': (.72, .74, .76), 'black': (.10, .10, .11)}


@register
@dataclass(frozen=True)
class Dumbbell(LabObject):
    category: ClassVar[str] = 'dumbbell'
    upright: ClassVar[bool] = False
    family: ClassVar[str] = 'octagonal'
    parts: ClassVar[tuple] = (('handle', 'handle', True), ('weights', 'other', False))
    grip_across_m: float = .032
    grip_length_m: float = .120          # exposed grip between the weights
    weight_across_m: float = .080
    weight_length_m: float = .040        # each weight, along the axis
    density: float = 2700.               # weights (hollow shells: 0.4-1.0 kg in all, a small vinyl dumbbell)
    grip_density: float = 2700.
    color: str = 'black'
    grip_color: str = 'chrome'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        def value(field, low, high):
            return round(draw(seed, key, field, low, high), 4)
        return cls(grip_across_m=value('grip_across_m', .030, .035), grip_length_m=value('grip_length_m', .100, .140),
                   weight_across_m=value('weight_across_m', .070, .090),
                   weight_length_m=value('weight_length_m', .030, .050),
                   density=round(draw(seed, key, 'density', 2000., 3500.)),
                   grip_density=round(draw(seed, key, 'grip_density', 2000., 3500.)),
                   color=choose(seed, key, 'color', tuple(WEIGHT_COLORS)),
                   grip_color=choose(seed, key, 'grip_color', tuple(GRIP_COLORS)))

    def geoms(self):
        axis_z, inner = self.weight_across_m/2, self.grip_length_m/2
        outer = inner+self.weight_length_m
        geoms = octagon_prism('grip', 'handle', -inner-OVERLAP_M, inner+OVERLAP_M, self.grip_across_m, GRIP_WALL_M, axis_z)
        for side, sign in (('left', -1.), ('right', 1.)):
            x0, x1 = sorted((sign*inner, sign*outer))
            geoms += octagon_prism(f'{side}', 'weights', x0, x1, self.weight_across_m, WEIGHT_WALL_M, axis_z)
            geoms += [octagon_plug(f'{side}_inner', 'weights', x0, x0+PLUG_M, self.weight_across_m, axis_z),
                      octagon_plug(f'{side}_outer', 'weights', x1-PLUG_M, x1, self.weight_across_m, axis_z)]
        return geoms

    def rgba(self):
        return (*WEIGHT_COLORS[self.color], 1.)

    def part_rgba(self, part):
        if part == 'handle' and GRIP_COLORS[self.grip_color] is not None:
            return (*GRIP_COLORS[self.grip_color], 1.)
        return self.rgba()

    def part_density(self, part):
        return self.grip_density if part == 'handle' else self.density
