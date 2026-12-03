"""Flashlights lying on the table (design 3.4): an octagonal head and an octagonal tube on one axis.

Object frame: origin on the table under the lens, z up, the tube along +x. Head and tube are shells of eight
face boxes on the same axis, the head's lens and the tube's tail closed by plugs. The tube is thinner than the
head, so a flashlight dropped level tips onto its tail and rests on the head's bottom face and the tail's edge,
a few degrees from level, as a real one does.
"""
from dataclasses import dataclass
from typing import ClassVar

from .base import OBJECT_SEED, LabObject, choose, draw, register
from .shapes import octagon_plug, octagon_prism

WALL_M = .003
PLUG_M = .004
OVERLAP_M = .004                       # the tube starts this far inside the head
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

    def geoms(self):
        axis_z = self.head_across_m/2
        head_end = self.head_length_m
        tail = head_end-OVERLAP_M+self.body_length_m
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
