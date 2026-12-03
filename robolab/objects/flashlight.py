"""Flashlights lying on the table (design 3.4): an octagonal head and an octagonal tube on one axis.

Object frame: origin on the table under the lens, z up, the tube along +x. Head and tube are shells of eight
face boxes on the same axis, the head's lens and the tube's tail closed by plugs. The tube is thinner than the
head, so a flashlight dropped level tips onto its tail and rests on the head's bottom face and the tail's edge,
a few degrees from level, as a real one does.

Grasps close across the head's or the tube's upright faces: the head at its middle, the tube nearest the centre
of mass first. Their heights allow for the tilt, so the fingertips clear the table near the tail.
"""
from dataclasses import dataclass
from typing import ClassVar

from .base import (FINGER_HALF_WIDTH_M, OBJECT_SEED, PAD_CENTRE_ABOVE_SITE_M, PAD_HALF_WIDTH_M, PAD_MARGIN_M,
                   PREFERENCE_STEP, GraspOption, LabObject, choose, draw, lowest_tipped_site, register, site_band,
                   tip_pitch)
from .shapes import octagon_plug, octagon_prism

WALL_M = .003
PLUG_M = .004
OVERLAP_M = .004                       # the tube starts this far inside the head
FINGER_GAP_M = .005                    # fingers on the tube stay this far from the head
GRASP_STEP_M = .020                    # spacing of the tube grasps
MAX_TUBE_GRASPS = 7
HEAD_STEP_M = .010                     # head grasps: the middle and this far either side
BODY_COLORS = {'black': (.12, .12, .13), 'silver': (.66, .68, .70), 'red': (.70, .14, .12), 'blue': (.16, .30, .62),
               'olive': (.36, .40, .22), 'orange': (.90, .45, .10)}
HEAD_COLORS = {'same': None, 'black': (.12, .12, .13), 'silver': (.66, .68, .70)}


@register
@dataclass(frozen=True)
class Flashlight(LabObject):
    category: ClassVar[str] = 'flashlight'
    upright: ClassVar[bool] = False
    family: ClassVar[str] = 'octagonal'
    parts: ClassVar[tuple] = (('head', 'head', True), ('handle', 'handle', True))
    head_across_m: float = .052
    head_length_m: float = .050
    body_across_m: float = .032
    body_length_m: float = .125
    density: float = 2000.
    color: str = 'black'
    head_color: str = 'same'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        def value(field, low, high):
            return round(draw(seed, key, field, low, high), 4)
        return cls(head_across_m=value('head_across_m', .045, .060), head_length_m=value('head_length_m', .040, .060),
                   body_across_m=value('body_across_m', .030, .035), body_length_m=value('body_length_m', .100, .150),
                   density=round(draw(seed, key, 'density', 1500., 2700.)),
                   color=choose(seed, key, 'color', tuple(BODY_COLORS)),
                   head_color=choose(seed, key, 'head_color', tuple(HEAD_COLORS)))

    def tail_x(self):
        return self.head_length_m-OVERLAP_M+self.body_length_m

    def rest_pitch(self):
        """Tilt onto the tail: about the head's bottom edge at the collar, the tail's edge starting
        (head - tube)/2 above the table."""
        return tip_pitch(self.centre_of_mass()[0], self.head_length_m, self.tail_x(),
                         (self.head_across_m-self.body_across_m)/2)

    def _option(self, part, x, across, preference, geom):
        axis_z, pitch = self.head_across_m/2, self.rest_pitch()
        _, high = site_band(axis_z-across/2, axis_z+across/2)
        z = max(axis_z-PAD_CENTRE_ABOVE_SITE_M, lowest_tipped_site(x, self.head_length_m, pitch))
        return [GraspOption(part, (x, 0., z), (0., 1., 0.), across, preference, geom)] if z <= high else []

    def grasp_options(self, part):
        if part == 'head':                     # the middle, then HEAD_STEP_M towards either end
            edge, middle = PAD_HALF_WIDTH_M+PAD_MARGIN_M, self.head_length_m/2
            if middle < edge:
                return []
            spots = [middle]+[middle+sign*HEAD_STEP_M for sign in (-1., 1.)
                              if edge <= middle+sign*HEAD_STEP_M <= self.head_length_m-edge]
            options = []
            for x in spots:
                options += self._option('head', x, self.head_across_m, PREFERENCE_STEP*(x != middle), 'head_2')
            return options
        if part != 'handle':
            return []
        first = self.head_length_m+FINGER_HALF_WIDTH_M+FINGER_GAP_M
        last = self.tail_x()-PAD_HALF_WIDTH_M-PAD_MARGIN_M
        if last < first:
            return []
        com = self.centre_of_mass()[0]
        spots = [first+GRASP_STEP_M*k for k in range(int((last-first)/GRASP_STEP_M)+1)]
        options = []
        for index, x in enumerate(sorted(spots, key=lambda x: abs(x-com))[:MAX_TUBE_GRASPS]):
            options += self._option('handle', x, self.body_across_m, PREFERENCE_STEP*index, 'tube_2')
        return options

    def geoms(self):
        axis_z = self.head_across_m/2
        head_end = self.head_length_m
        tail = self.tail_x()
        return (octagon_prism('head', 'head', 0., head_end, self.head_across_m, WALL_M, axis_z)
                + [octagon_plug('lens', 'head', 0., PLUG_M, self.head_across_m, axis_z),
                   octagon_plug('collar', 'head', head_end-PLUG_M, head_end, self.head_across_m, axis_z)]
                + octagon_prism('tube', 'handle', head_end-OVERLAP_M, tail, self.body_across_m, WALL_M, axis_z)
                + [octagon_plug('tail', 'handle', tail-PLUG_M, tail, self.body_across_m, axis_z)])

    def rgba(self):
        return (*BODY_COLORS[self.color], 1.)

    def part_rgba(self, part):
        if part == 'head' and HEAD_COLORS[self.head_color] is not None:
            return (*HEAD_COLORS[self.head_color], 1.)
        return self.rgba()
