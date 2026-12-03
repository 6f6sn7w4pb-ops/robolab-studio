"""Hammers lying on the table (design 3.4): an octagonal handle and a box head across its end.

Object frame: origin on the table under the head's centre, z up, the handle along +x. The head lies on a side
face; the handle's axis passes through the head's centre, so with a handle no thicker than the head the hammer
rests on the head and the handle's end. The handle is a shell of eight face boxes closed by a plug at its end.

Grasps close on the handle's two upright faces, nearest the centre of mass first (the heavy head turns a hammer
held far from it), or along the handle on the head, beside the handle.
"""
from dataclasses import dataclass
from typing import ClassVar

from .base import (FINGER_HALF_WIDTH_M, LOWEST_SITE_M, OBJECT_SEED, PAD_CENTRE_ABOVE_SITE_M, PAD_HALF_WIDTH_M,
                   PAD_MARGIN_M, PREFERENCE_STEP, GeomSpec, GraspOption, LabObject, choose, draw, lowest_tipped_site,
                   register, site_band, tip_pitch)
from .shapes import octagon_plug, octagon_prism

HANDLE_WALL_M = .004
HANDLE_EMBED_M = .006                  # the handle starts this far inside the head
FINGER_GAP_M = .005                    # fingers stay this far from a wider part next to the one they hold
GRASP_STEP_M = .025                    # spacing of the handle grasps
HEAD_STEP_M = .010                     # spacing of the head grasps
MAX_HANDLE_GRASPS = 6
HANDLE_COLORS = {'wood': (.62, .44, .25), 'dark_wood': (.42, .28, .16), 'black': (.13, .13, .14),
                 'red': (.72, .16, .12), 'yellow': (.90, .72, .12), 'blue': (.18, .32, .62)}
HEAD_COLORS = {'steel': (.58, .60, .63), 'dark_steel': (.32, .33, .35), 'black': (.15, .15, .16)}


@register
@dataclass(frozen=True)
class Hammer(LabObject):
    category: ClassVar[str] = 'hammer'
    upright: ClassVar[bool] = False
    family: ClassVar[str] = 'octagonal'
    parts: ClassVar[tuple] = (('handle', 'handle', True), ('head', 'head', True))
    handle_length_m: float = .210        # exposed length beyond the head
    handle_across_m: float = .032        # across the octagon's flats
    head_length_m: float = .105          # across the handle (y)
    head_width_m: float = .035           # along the handle (x)
    head_height_m: float = .033          # up, at least the handle's thickness
    density: float = 700.                # handle (a hollow shell, so its density is the material's)
    head_density: float = 3000.
    color: str = 'wood'
    head_color: str = 'steel'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        def value(field, low, high):
            return round(draw(seed, key, field, low, high), 4)
        across = value('handle_across_m', .030, .035)
        return cls(handle_length_m=value('handle_length_m', .180, .250), handle_across_m=across,
                   head_length_m=value('head_length_m', .090, .120), head_width_m=value('head_width_m', .030, .040),
                   head_height_m=max(across, value('head_height_m', .030, .035)),
                   density=round(draw(seed, key, 'density', 500., 900.)),
                   head_density=round(draw(seed, key, 'head_density', 2000., 3500.)),
                   color=choose(seed, key, 'color', tuple(HANDLE_COLORS)),
                   head_color=choose(seed, key, 'head_color', tuple(HEAD_COLORS)))

    def handle_span(self):
        """(start, end) of the handle's exposed length along x."""
        return self.head_width_m/2, self.head_width_m/2+self.handle_length_m

    def rest_pitch(self):
        """The hammer lies on the head's bottom face; a handle thinner than the head leaves its end up to 2.5 mm
        above the table, and the hammer tips onto it if its centre of mass is beyond the head."""
        start, end = self.handle_span()
        return tip_pitch(self.centre_of_mass()[0], start, end, (self.head_height_m-self.handle_across_m)/2)

    def handle_options(self):
        start, end = self.handle_span()
        axis_z, across = self.head_height_m/2, self.handle_across_m
        pitch = self.rest_pitch()
        first, last = start+FINGER_HALF_WIDTH_M+FINGER_GAP_M, end-PAD_HALF_WIDTH_M-PAD_MARGIN_M
        if last < first:
            return []
        com = self.centre_of_mass()[0]
        spots = [first+GRASP_STEP_M*k for k in range(int((last-first)/GRASP_STEP_M)+1)]
        spots = sorted(spots, key=lambda x: abs(x-com))[:MAX_HANDLE_GRASPS]
        _, high = site_band(axis_z-across/2, axis_z+across/2)
        options = []
        for index, x in enumerate(spots):
            z = max(axis_z-PAD_CENTRE_ABOVE_SITE_M, lowest_tipped_site(x, start, pitch))   # pads on the axis if possible
            if z <= high:
                options.append(GraspOption('handle', (x, 0., z), (0., 1., 0.), across, PREFERENCE_STEP*index, 'handle_2'))
        return options

    def head_options(self):
        """Closing along the handle, across the head's width, on either side of the handle: nearest the handle
        first (the fingers' width keeps them FINGER_GAP_M from it), then every HEAD_STEP_M out to the head's end."""
        nearest = self.handle_across_m/2+FINGER_HALF_WIDTH_M+FINGER_GAP_M
        farthest = self.head_length_m/2-PAD_HALF_WIDTH_M-PAD_MARGIN_M
        low, high = site_band(0., self.head_height_m)
        low = max(low, LOWEST_SITE_M)
        if farthest < nearest or high < low:
            return []
        z = (low+high)/2
        sides = [nearest+HEAD_STEP_M*k for k in range(int((farthest-nearest)/HEAD_STEP_M+1e-9)+1)]
        return [GraspOption('head', (0., sign*y, z), (1., 0., 0.), self.head_width_m, PREFERENCE_STEP*index, 'head')
                for index, y in enumerate(sides) for sign in (1., -1.)]

    def grasp_options(self, part):
        if part == 'handle':
            return self.handle_options()
        if part == 'head':
            return self.head_options()
        return []

    def geoms(self):
        axis_z = self.head_height_m/2
        start, end = self.head_width_m/2-HANDLE_EMBED_M, self.head_width_m/2+self.handle_length_m
        return [GeomSpec('head', 'box', (self.head_width_m/2, self.head_length_m/2, self.head_height_m/2),
                         (0., 0., axis_z), 'head')]+octagon_prism(
            'handle', 'handle', start, end, self.handle_across_m, HANDLE_WALL_M, axis_z)+[
            octagon_plug('handle_end', 'handle', end-HANDLE_WALL_M, end, self.handle_across_m, axis_z)]

    def rgba(self):
        return (*HANDLE_COLORS[self.color], 1.)

    def part_rgba(self, part):
        return (*HEAD_COLORS[self.head_color], 1.) if part == 'head' else self.rgba()

    def part_density(self, part):
        return self.head_density if part == 'head' else self.density
