"""Frying pans (design 3.4): a shallow round wall and floor, and a straight handle rising a little.

Only the handle is asked for: the pan is too wide for the gripper, and a pan grasped by its rim turns between the
fingers (rim experiment, design 3.5.1), so the pan is part type 'other'. Like a cup, the wall stands on the table
and the floor floats 1 mm above it. Object frame: origin on the table at the pan's centre, z up, handle along +x;
the handle's top is level with the rim where it leaves the wall.

Handle grasps close across the handle, nearest the pan first: the pan's weight turns a pan held far out.
"""
from dataclasses import dataclass
import math
from typing import ClassVar

from .base import (FINGER_HALF_WIDTH_M, LOWEST_SITE_M, OBJECT_SEED, PAD_CENTRE_ABOVE_SITE_M, PAD_HALF_WIDTH_M,
                   PAD_MARGIN_M, PREFERENCE_STEP, GeomSpec, GraspOption, LabObject, choose, draw, pitch_quat,
                   register, site_band)
from .shapes import wall_ring

SEGMENTS = 32
FLOOR_LIFT_M = .001
FLOOR_THICKNESS_M = .004
FINGER_GAP_M = .005             # fingers stay this far outside the wall
GRASP_STEP_M = .025             # spacing of the handle grasps
MAX_HANDLE_GRASPS = 5
PAN_COLORS = {'black': (.13, .13, .14), 'graphite': (.30, .31, .33), 'steel': (.62, .64, .66), 'red': (.62, .15, .12),
              'teal': (.15, .42, .45)}
HANDLE_COLORS = {'black': (.10, .10, .11), 'wood': (.58, .40, .23), 'steel': (.55, .57, .60)}


@register
@dataclass(frozen=True)
class FryingPan(LabObject):
    category: ClassVar[str] = 'frying_pan'
    upright: ClassVar[bool] = True
    family: ClassVar[str] = 'straight'
    parts: ClassVar[tuple] = (('handle', 'handle', True), ('pan', 'other', False))
    diameter_m: float = .190
    wall_height_m: float = .042
    wall_m: float = .004
    handle_length_m: float = .175
    handle_width_m: float = .030         # across (y)
    handle_height_m: float = .030        # up
    handle_pitch_deg: float = 10.        # rising away from the pan
    density: float = 1500.
    handle_density: float = 700.
    color: str = 'black'
    handle_color: str = 'black'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        def value(field, low, high, digits=4):
            return round(draw(seed, key, field, low, high), digits)
        return cls(diameter_m=value('diameter_m', .160, .220), wall_height_m=value('wall_height_m', .035, .050),
                   wall_m=value('wall_m', .003, .005), handle_length_m=value('handle_length_m', .150, .200),
                   handle_width_m=value('handle_width_m', .028, .032), handle_height_m=value('handle_height_m', .028, .032),
                   handle_pitch_deg=value('handle_pitch_deg', 6., 15., 1), density=round(draw(seed, key, 'density', 1000., 2000.)),
                   handle_density=round(draw(seed, key, 'handle_density', 500., 900.)),
                   color=choose(seed, key, 'color', tuple(PAN_COLORS)),
                   handle_color=choose(seed, key, 'handle_color', tuple(HANDLE_COLORS)))

    def handle_axis(self):
        """(root, unit direction) of the handle's centre line in the x-z plane."""
        pitch = math.radians(self.handle_pitch_deg)
        root = (self.diameter_m/2-self.wall_m/2, self.wall_height_m-self.handle_height_m/2)
        return root, (math.cos(pitch), math.sin(pitch))

    def grasp_options(self, part):
        """Closing across the handle (its sides stay upright), pads centred on its centre line where the
        fingertips clear the table, from just outside the wall outwards."""
        if part != 'handle':
            return []
        (x0, z0), (dx, dz) = self.handle_axis()
        radius = self.diameter_m/2
        first = (radius+FINGER_HALF_WIDTH_M+FINGER_GAP_M-x0)/dx
        last = self.handle_length_m-(PAD_HALF_WIDTH_M+PAD_MARGIN_M)/dx
        if last < first:
            return []
        half_height = self.handle_height_m/2/dx-PAD_HALF_WIDTH_M*dz/dx       # upright, less the slope under a pad
        options = []
        for index in range(min(MAX_HANDLE_GRASPS, int((last-first)/GRASP_STEP_M)+1)):
            s = first+GRASP_STEP_M*index
            x, centre = x0+dx*s, z0+dz*s
            low, high = site_band(centre-half_height, centre+half_height)
            z = max(centre-PAD_CENTRE_ABOVE_SITE_M, LOWEST_SITE_M, low)
            if z <= high:
                options.append(GraspOption('handle', (x, 0., z), (0., 1., 0.), self.handle_width_m,
                                           PREFERENCE_STEP*index, 'handle'))
        return options

    def geoms(self):
        radius = self.diameter_m/2
        (x0, z0), (dx, dz) = self.handle_axis()
        half = self.handle_length_m/2
        return wall_ring('wall', 'pan', radius, 0., self.wall_height_m, self.wall_m, SEGMENTS)+[
            GeomSpec('floor', 'cylinder', (radius-self.wall_m/2, FLOOR_THICKNESS_M/2),
                     (0., 0., FLOOR_LIFT_M+FLOOR_THICKNESS_M/2), 'pan'),
            GeomSpec('handle', 'box', (half, self.handle_width_m/2, self.handle_height_m/2),
                     (x0+dx*half, 0., z0+dz*half), 'handle', pitch_quat(-math.radians(self.handle_pitch_deg)))]

    def rgba(self):
        return (*PAN_COLORS[self.color], 1.)

    def part_rgba(self, part):
        return (*HANDLE_COLORS[self.handle_color], 1.) if part == 'handle' else self.rgba()

    def part_density(self, part):
        return self.handle_density if part == 'handle' else self.density
