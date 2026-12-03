"""Bottles (design 3.4): a round body with a dome shoulder, a neck and a cap, standing on a ring of small feet.

Object frame: origin on the table at the bottle's axis, z up. The body cylinder floats 1 mm above the table on
twelve 3 mm feet (a cylinder face standing on the table gets one contact point and slides). The shoulder is the
upper half of an ellipsoid on top of the body; the neck starts inside it.

Asked parts: the cap and the neck. The body is not asked (user decision, 2026-12-03): a vertical grasp of the
body leaves the shoulder, neck and cap (6.8-9.4 cm) between the fingers below the hand, which has about 7.3 cm
there, so only 19 of 200 sampled bottles would fit.
"""
from dataclasses import dataclass
import math
from typing import ClassVar

from .base import (FINGERTIP_BELOW_SITE_M, OBJECT_SEED, PREFERENCE_STEP, GeomSpec, GraspOption, LabObject, choose,
                   draw, horizontal, register, site_band)
from .shapes import feet_ring

BODY_LIFT_M = .001
ANGLES = (0., 30., 60., 90., 120., 150.)      # round parts: any closing direction (each tried both ways)
SHOULDER_GAP_M = .003           # neck grasps: fingertips this far above the neck's foot
BOTTLE_COLORS = {'sky': (.55, .70, .85), 'green': (.25, .55, .35), 'amber': (.65, .42, .15), 'white': (.92, .92, .92),
                 'frost': (.78, .82, .85), 'red': (.75, .20, .18), 'teal': (.20, .55, .58)}
CAP_COLORS = {'white': (.95, .95, .95), 'blue': (.15, .30, .70), 'red': (.80, .15, .12), 'black': (.12, .12, .13),
              'green': (.20, .60, .25), 'yellow': (.92, .78, .15), 'orange': (.92, .48, .12)}


@register
@dataclass(frozen=True)
class Bottle(LabObject):
    category: ClassVar[str] = 'bottle'
    upright: ClassVar[bool] = True
    family: ClassVar[str] = 'round'
    parts: ClassVar[tuple] = (('cap', 'cap', True), ('neck', 'neck', True), ('body', 'body', False))
    body_diameter_m: float = .060
    height_m: float = .190               # total, cap included
    shoulder_m: float = .025             # height of the dome above the body cylinder
    neck_diameter_m: float = .030
    neck_length_m: float = .040          # exposed neck between the shoulder and the cap
    # The cap is this much wider than the neck: at most 2 mm, since the fingers above the pads, 0.4-1 mm behind
    # them there, meet a cap overhanging the neck by more than about 1 mm before the pads close on a short
    # neck (A3b: 3 of 10 trial neck grasps with 2.2-2.9 mm overhang did).
    cap_extra_m: float = .001
    cap_height_m: float = .021
    density: float = 700.
    color: str = 'sky'
    cap_color: str = 'white'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        def value(field, low, high):
            return round(draw(seed, key, field, low, high), 4)
        return cls(body_diameter_m=value('body_diameter_m', .050, .070), height_m=value('height_m', .160, .220),
                   shoulder_m=value('shoulder_m', .020, .030), neck_diameter_m=value('neck_diameter_m', .025, .035),
                   neck_length_m=value('neck_length_m', .030, .045), cap_extra_m=value('cap_extra_m', .000, .002),
                   cap_height_m=value('cap_height_m', .018, .024), density=round(draw(seed, key, 'density', 400., 1000.)),
                   color=choose(seed, key, 'color', tuple(BOTTLE_COLORS)),
                   cap_color=choose(seed, key, 'cap_color', tuple(CAP_COLORS)))

    def levels(self):
        """(body cylinder top, neck bottom where it leaves the shoulder, cap bottom)."""
        radius, neck = self.body_diameter_m/2, self.neck_diameter_m/2
        cap_bottom = self.height_m-self.cap_height_m
        shoulder_at_neck = self.shoulder_m*math.sqrt(1-(neck/radius)**2)
        body_top = cap_bottom-self.neck_length_m-shoulder_at_neck
        return body_top, body_top+shoulder_at_neck, cap_bottom

    def grasp_options(self, part):
        """Closing across the cap or the neck, the pads inside its height. On the neck the pads sit as low as the
        fingertips' clearance from the shoulder allows: the fingers above the pads are within 0.4-3 mm of the
        pads' plane and would meet the wider cap first if the pads were close below it."""
        _, neck_foot, cap_bottom = self.levels()
        if part == 'cap':
            low, high = site_band(cap_bottom, self.height_m)
            z, width = (low+high)/2, self.neck_diameter_m+self.cap_extra_m
        elif part == 'neck':
            low, high = site_band(neck_foot, cap_bottom)
            z, width = max(low, neck_foot+FINGERTIP_BELOW_SITE_M+SHOULDER_GAP_M), self.neck_diameter_m
        else:
            return []
        if z > high+1e-12:
            return []
        return [GraspOption(part, (0., 0., z), horizontal(angle), width, PREFERENCE_STEP*index, part)
                for index, angle in enumerate(ANGLES)]

    def geoms(self):
        radius, neck, cap = self.body_diameter_m/2, self.neck_diameter_m/2, (self.neck_diameter_m+self.cap_extra_m)/2
        body_top, _, cap_bottom = self.levels()
        return feet_ring('foot', 'body', radius)+[
            GeomSpec('body', 'cylinder', (radius, (body_top-BODY_LIFT_M)/2), (0., 0., (body_top+BODY_LIFT_M)/2), 'body'),
            GeomSpec('shoulder', 'ellipsoid', (radius, radius, self.shoulder_m), (0., 0., body_top), 'body'),
            GeomSpec('neck', 'cylinder', (neck, (cap_bottom-body_top)/2), (0., 0., (body_top+cap_bottom)/2), 'neck'),
            GeomSpec('cap', 'cylinder', (cap, self.cap_height_m/2), (0., 0., cap_bottom+self.cap_height_m/2), 'cap')]

    def rgba(self):
        return (*BOTTLE_COLORS[self.color], 1.)

    def part_rgba(self, part):
        return (*CAP_COLORS[self.cap_color], 1.) if part == 'cap' else self.rgba()
