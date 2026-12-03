"""Dumbbells lying on the table (design 3.4, a held-out category): an octagonal grip between two octagonal weights.

Object frame: origin on the table under the middle of the grip, z up, the axis along x. The weights are shells
of eight face boxes closed by plugs at both ends; they rest on a face, so the dumbbell cannot roll, and hold the
grip clear of the table. The grip is an octagonal shell on the same axis whose ends run OVERLAP_M into the
weights. Only the grip ('handle') is asked for; the weights are part type 'other'.

Grip grasps close across the grip's upright faces with the pads centred on its axis: the middle first (the centre
of mass), then GRASP_STEP_M at a time towards either weight, the fingers FINGER_GAP_M clear of the weights. The
hand stays above the weights (its lowest point between the fingers is 12 cm or more above the table) and its two
end pieces, more than 73 mm out along the closing axis, pass beside them.
"""
from dataclasses import dataclass
from typing import ClassVar

from .base import (FINGER_HALF_WIDTH_M, LOWEST_SITE_M, OBJECT_SEED, PAD_CENTRE_ABOVE_SITE_M, PREFERENCE_STEP,
                   GraspOption, LabObject, choose, draw, register, site_band)
from .shapes import octagon_plug, octagon_prism

WEIGHT_WALL_M = .005
GRIP_WALL_M = .003
PLUG_M = .005
OVERLAP_M = .004                       # the grip runs this far into each weight
FINGER_GAP_M = .005                    # fingers stay this far from the weights
GRASP_STEP_M = .015                    # spacing of the grip grasps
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

    def grasp_options(self, part):
        if part != 'handle':
            return []
        axis_z = self.weight_across_m/2
        low, high = site_band(axis_z-self.grip_across_m/2, axis_z+self.grip_across_m/2)
        z = max(axis_z-PAD_CENTRE_ABOVE_SITE_M, LOWEST_SITE_M, low)
        reach = self.grip_length_m/2-FINGER_HALF_WIDTH_M-FINGER_GAP_M
        if z > high or reach < 0:
            return []
        steps = int(reach/GRASP_STEP_M+1e-9)
        spots = [0.]+[sign*GRASP_STEP_M*k for k in range(1, steps+1) for sign in (-1., 1.)]
        return [GraspOption('handle', (x, 0., z), (0., 1., 0.), self.grip_across_m,
                            PREFERENCE_STEP*round(abs(x)/GRASP_STEP_M), 'grip_2') for x in spots]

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
