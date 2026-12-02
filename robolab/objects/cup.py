"""Mugs and tumblers (design sections 3.2, 3.4, 3.5).

The wall is a ring of 24 boxes; the top 2 cm of each is a separate box, the rim. The wall stands on the table
and the round bottom floats 1 mm above it: a cylinder face standing on the table gives MuJoCo one contact point,
and in the rim experiment such a cup slid by about 1 mm/s. A mug's handle (D-shaped: two arms and an outer bar;
or a half-ellipse ring) stays below the rim band, so the rim is only ever the top of the wall,
and leaves at least 2.5 cm between itself and the wall and between its arms. A ring handle is a chain of
capsules with a round section; a D handle is three boxes.

Object frame: origin on the table at the cup's axis, z up, the handle towards +x.
"""
from dataclasses import dataclass
import math
from typing import ClassVar

from .base import OBJECT_SEED, GeomSpec, LabObject, choose, draw, pitch_quat, register, yaw_quat

SEGMENTS = 24
RIM_HEIGHT_M = .020
BOTTOM_LIFT_M = .001
BOTTOM_THICKNESS_M = .005
HANDLE_FLOOR_M = .003          # lowest handle point above the table
HANDLE_MIN_OPENING_M = .025
RING_SEGMENTS = 10                     # even, so the outermost point is a joint (exact clearance)
MUG_COLORS = {'white': (.95, .95, .96), 'cream': (.91, .84, .68), 'red': (.66, .15, .13), 'blue': (.17, .31, .60),
              'green': (.22, .47, .30), 'black': (.13, .13, .14), 'grey': (.52, .54, .56), 'yellow': (.88, .70, .18)}
# Opaque tints: rendered transparency looks very unlike the real glass on camera (design 3.4).
TUMBLER_COLORS = {'smoke': (.45, .47, .50), 'amber': (.72, .48, .18), 'sea_green': (.36, .58, .52),
                  'sky': (.50, .66, .80), 'frost': (.80, .83, .86), 'rose': (.78, .52, .56)}


def cup_wall(outer_diameter, height, wall):
    """Body and rim boxes of the wall, and the floating bottom disk."""
    radius = outer_diameter/2
    middle = radius-wall/2
    half_width = radius*math.tan(math.pi/SEGMENTS)          # the outer faces meet at the polygon corners
    lower = height-RIM_HEIGHT_M
    geoms = []
    for k in range(SEGMENTS):
        angle = 360.*k/SEGMENTS
        x, y = middle*math.cos(math.radians(angle)), middle*math.sin(math.radians(angle))
        quat = yaw_quat(angle)
        geoms.append(GeomSpec(f'body_{k:02d}', 'box', (wall/2, half_width, lower/2), (x, y, lower/2), 'body', quat))
        geoms.append(GeomSpec(f'rim_{k:02d}', 'box', (wall/2, half_width, RIM_HEIGHT_M/2),
                              (x, y, lower+RIM_HEIGHT_M/2), 'rim', quat))
    geoms.append(GeomSpec('bottom', 'cylinder', (middle, BOTTOM_THICKNESS_M/2),
                          (0., 0., BOTTOM_LIFT_M+BOTTOM_THICKNESS_M/2), 'bottom'))
    return geoms


def handle_opening(height, bar, opening, offset):
    """(low, high) of the handle's inner opening: inside the band from HANDLE_FLOOR_M to the rim."""
    low_limit, high_limit = HANDLE_FLOOR_M+bar, height-RIM_HEIGHT_M-bar
    opening = min(opening, high_limit-low_limit)
    low = low_limit+(high_limit-low_limit-opening)*offset
    return low, low+opening


def d_handle(radius, wall, low, high, reach, bar, width):
    inner = radius-wall/2                                    # the arms start inside the wall
    outer = radius+reach+bar
    half_x, centre_x = (outer-inner)/2, (outer+inner)/2
    return [GeomSpec('handle_top', 'box', (half_x, width/2, bar/2), (centre_x, 0., high+bar/2), 'handle'),
            GeomSpec('handle_bottom', 'box', (half_x, width/2, bar/2), (centre_x, 0., low-bar/2), 'handle'),
            GeomSpec('handle_side', 'box', (bar/2, width/2, (high-low)/2+bar), (radius+reach+bar/2, 0., (low+high)/2),
                     'handle')]


def ring_handle(radius, wall, low, high, reach, bar, width):
    """A half ellipse of capsules (round section, diameter `bar`) in the x-z plane; neighbouring capsules
    share their end points, so the joints are smooth. The ends reach exactly to the wall's inner face and
    the inner edge passes `reach` from the wall's outer face at mid-height."""
    del width                                                # the section is round
    r = bar/2
    start = radius-wall+r                                    # the end caps stop at the wall's inner face
    across = reach+r+radius-start                            # horizontal semi-axis of the centre line
    up = (high-low)/2+r                                      # vertical semi-axis
    centre_z = (low+high)/2
    points = [(start+across*math.cos(phi), centre_z+up*math.sin(phi))
              for phi in (math.pi*(i/RING_SEGMENTS-.5) for i in range(RING_SEGMENTS+1))]
    geoms = []
    for i, ((x0, z0), (x1, z1)) in enumerate(zip(points, points[1:])):
        half = math.hypot(x1-x0, z1-z0)/2
        quat = pitch_quat(math.atan2(x1-x0, z1-z0))       # the capsule axis (local z) along the segment
        geoms.append(GeomSpec(f'handle_{i}', 'capsule', (r, half), ((x0+x1)/2, 0., (z0+z1)/2), 'handle', quat))
    return geoms


@register
@dataclass(frozen=True)
class Mug(LabObject):
    category: ClassVar[str] = 'mug'
    upright: ClassVar[bool] = True
    parts: ClassVar[tuple] = (('handle', 'handle', True), ('body', 'body', True), ('rim', 'rim', True),
                              ('bottom', 'other', False))
    outer_diameter_m: float = .068
    height_m: float = .090
    wall_m: float = .005
    handle_style: str = 'd'              # 'd' or 'ring'
    handle_reach_m: float = .028         # clearance between the wall and the handle's outer bar
    handle_bar_m: float = .009           # bar thickness
    handle_width_m: float = .012         # bar width across the handle plane (D handles; ring sections are round)
    handle_opening_m: float = .032       # vertical clearance between the arms (capped by the cup height)
    handle_offset: float = .5            # where the opening sits in the free band below the rim (0 low, 1 high)
    density: float = 1200.
    color: str = 'white'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        def value(field, low, high, digits=4):
            return round(draw(seed, key, field, low, high), digits)
        return cls(outer_diameter_m=value('outer_diameter_m', .065, .070), height_m=value('height_m', .070, .100),
                   wall_m=value('wall_m', .004, .006), handle_style=choose(seed, key, 'handle_style', ('d', 'ring')),
                   handle_reach_m=value('handle_reach_m', .025, .032), handle_bar_m=value('handle_bar_m', .008, .011),
                   handle_width_m=value('handle_width_m', .010, .014),
                   handle_opening_m=value('handle_opening_m', .025, .040), handle_offset=value('handle_offset', .2, .8, 3),
                   density=round(draw(seed, key, 'density', 900., 1500.)),
                   color=choose(seed, key, 'color', tuple(MUG_COLORS)))

    def handle_band(self):
        return handle_opening(self.height_m, self.handle_bar_m, self.handle_opening_m, self.handle_offset)

    def geoms(self):
        low, high = self.handle_band()
        build = d_handle if self.handle_style == 'd' else ring_handle
        return cup_wall(self.outer_diameter_m, self.height_m, self.wall_m)+build(
            self.outer_diameter_m/2, self.wall_m, low, high, self.handle_reach_m, self.handle_bar_m, self.handle_width_m)

    def rgba(self):
        return (*MUG_COLORS[self.color], 1.)


@register
@dataclass(frozen=True)
class Tumbler(LabObject):
    category: ClassVar[str] = 'tumbler'
    upright: ClassVar[bool] = True
    parts: ClassVar[tuple] = (('body', 'body', True), ('rim', 'rim', True), ('bottom', 'other', False))
    outer_diameter_m: float = .068
    height_m: float = .105
    wall_m: float = .0045
    density: float = 1200.
    color: str = 'smoke'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        def value(field, low, high):
            return round(draw(seed, key, field, low, high), 4)
        return cls(outer_diameter_m=value('outer_diameter_m', .065, .070), height_m=value('height_m', .090, .120),
                   wall_m=value('wall_m', .004, .005), density=round(draw(seed, key, 'density', 900., 1500.)),
                   color=choose(seed, key, 'color', tuple(TUMBLER_COLORS)))

    def geoms(self):
        return cup_wall(self.outer_diameter_m, self.height_m, self.wall_m)

    def rgba(self):
        return (*TUMBLER_COLORS[self.color], 1.)
