"""Spray cans (design 3.4, a held-out category): a tall round can and a cap the same width or a little narrower.

Object frame: origin on the table at the can's axis, z up. Like a tumbler, the can's wall is a ring of 24 boxes
standing on the table (box faces give the pads several contact points) and its floor floats 1 mm above it; a
disk closes the can's top. The cap is a second ring of boxes on top of the can, closed by its own top disk.

Asked parts: the cap and the body, both grasped across the axis from above (six directions, each tried both
ways), closing on two flat wall faces:
- the cap: the fingertips stay TOP_GAP_M above the can's top (the can is up to 2 mm a side wider than the cap
  and would meet the fingers below the pads), the pads inside the cap; the cap is at least 3 cm tall for this;
- the body: the pads inside the can's wall, as near the centre of mass as the hand allows. The cap's top must
  stay HAND_GAP_M below the hand, so every sampled can (14-20 cm) is held a little above its centre of mass,
  as low as the hand allows.
"""
from dataclasses import dataclass
from typing import ClassVar

from .base import (FINGERTIP_BELOW_SITE_M, HAND_ABOVE_SITE_M, HAND_GAP_M, LOWEST_SITE_M, OBJECT_SEED,
                   PAD_CENTRE_ABOVE_SITE_M, PREFERENCE_STEP, GeomSpec, GraspOption, LabObject, choose, draw,
                   horizontal, register, site_band)
from .shapes import wall_ring

SEGMENTS = 24
FLOOR_LIFT_M = .001
DISK_M = .004                   # thickness of the floor, the can's top and the cap's top
ANGLES = (0., 30., 60., 90., 120., 150.)      # closing on two flat faces (the faces are 15 degrees apart)
TOP_GAP_M = .003                # cap grasps: the fingertips stay this far above the can's top
CAN_COLORS = {'white': (.92, .92, .92), 'red': (.75, .16, .14), 'blue': (.16, .32, .68), 'black': (.12, .12, .13),
              'yellow': (.92, .76, .14), 'green': (.20, .52, .28), 'silver': (.70, .72, .74), 'orange': (.92, .46, .12)}
CAP_COLORS = {'white': (.95, .95, .95), 'black': (.10, .10, .11), 'red': (.80, .14, .12), 'blue': (.18, .36, .78),
              'grey': (.55, .57, .60), 'light_blue': (.62, .76, .88)}


@register
@dataclass(frozen=True)
class SprayCan(LabObject):
    category: ClassVar[str] = 'spray_can'
    upright: ClassVar[bool] = True
    family: ClassVar[str] = 'round'
    parts: ClassVar[tuple] = (('cap', 'cap', True), ('body', 'body', True))
    diameter_m: float = .058
    height_m: float = .170               # total, cap included
    cap_height_m: float = .036
    cap_inset_m: float = .001            # the cap's radius is this much smaller than the can's (0-2 mm)
    wall_m: float = .004
    cap_wall_m: float = .003
    density: float = 2200.
    cap_density: float = 1000.
    color: str = 'white'
    cap_color: str = 'white'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        def value(field, low, high):
            return round(draw(seed, key, field, low, high), 4)
        return cls(diameter_m=value('diameter_m', .050, .065), height_m=value('height_m', .140, .200),
                   cap_height_m=value('cap_height_m', .030, .045), cap_inset_m=value('cap_inset_m', .000, .002),
                   wall_m=value('wall_m', .0035, .0045), cap_wall_m=value('cap_wall_m', .0025, .0035),
                   density=round(draw(seed, key, 'density', 1500., 3000.)),
                   cap_density=round(draw(seed, key, 'cap_density', 900., 1200.)),
                   color=choose(seed, key, 'color', tuple(CAN_COLORS)),
                   cap_color=choose(seed, key, 'cap_color', tuple(CAP_COLORS)))

    def body_top(self):
        return self.height_m-self.cap_height_m

    def grasp_options(self, part):
        top = self.body_top()
        if part == 'cap':
            low, high = site_band(top, self.height_m)
            low = max(low, top+FINGERTIP_BELOW_SITE_M+TOP_GAP_M)
            z, width = (low+high)/2, self.diameter_m-2*self.cap_inset_m
        elif part == 'body':
            low, high = site_band(0., top)
            low = max(low, LOWEST_SITE_M, self.height_m-HAND_ABOVE_SITE_M+HAND_GAP_M)
            z, width = min(max(self.centre_of_mass()[2]-PAD_CENTRE_ABOVE_SITE_M, low), high), self.diameter_m
        else:
            return []
        if high < low:
            return []
        return [GraspOption(part, (0., 0., z), horizontal(angle), width, PREFERENCE_STEP*index,
                            f'{part}_{int(round(angle/15)) % SEGMENTS:02d}') for index, angle in enumerate(ANGLES)]

    def geoms(self):
        radius, cap = self.diameter_m/2, self.diameter_m/2-self.cap_inset_m
        top = self.body_top()
        return (wall_ring('body', 'body', radius, 0., top, self.wall_m, SEGMENTS)
                + [GeomSpec('floor', 'cylinder', (radius-self.wall_m, DISK_M/2), (0., 0., FLOOR_LIFT_M+DISK_M/2), 'body'),
                   GeomSpec('top', 'cylinder', (radius-self.wall_m, DISK_M/2), (0., 0., top-DISK_M/2), 'body')]
                + wall_ring('cap', 'cap', cap, top, self.height_m, self.cap_wall_m, SEGMENTS)
                + [GeomSpec('cap_top', 'cylinder', (cap-self.cap_wall_m, DISK_M/2), (0., 0., self.height_m-DISK_M/2),
                            'cap')])

    def rgba(self):
        return (*CAN_COLORS[self.color], 1.)

    def part_rgba(self, part):
        return (*CAP_COLORS[self.cap_color], 1.) if part == 'cap' else self.rgba()

    def part_density(self, part):
        return self.cap_density if part == 'cap' else self.density
