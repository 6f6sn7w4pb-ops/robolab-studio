"""Phase C: odd shapes whose parts are named by geometry (docs/DATA_GENERATOR_DESIGN_BC.md, decided 2026-12-14).

C1 categories, each naming its parts by one kind of word the design proposes (docs/DATA_GENERATOR_DESIGN_BC.md):

- L-shaped block: size words, long arm and short arm;
- knobbed block: role words, knob and base;
- peg board: shape words, round peg and square peg (which side is which is drawn, so position does not tell);
- stepped tower: position words, top, middle and bottom tier;
- rod: shape words, rounded end and square end (the two halves are the same but for their ends);
- step block: height words, low step and high step;
- post board: height words, tall post and short post (which side is which is drawn);
- T-shaped block, the held-out C1 category: its stem and crossbar are the long arm and the short arm, the L-shaped
  block's part words on another shape;

and one C2 category, the block cluster: a base with different pieces on it, each part named by its kind.

Every object has one colour, so only geometry tells its parts apart. Everything lies or stands on box faces
(design 3.2: nothing round rests on the table), and every part that may be asked for is at most 7 cm across the
fingers. Their grasp options come from one generic generator (OddShape.grasp_options) instead of per-category
code: the parts are boxes, standing cylinders and spheres, whose ways to be held the teacher already knows
(grasp_teacher.shape_options); the teacher's exact clearance check sorts out the options that meet another part.

Object frame: origin on the table under the middle of the object's footprint, z up.
"""
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .base import (FINGERTIP_BELOW_SITE_M, LOWEST_SITE_M, OBJECT_SEED, PAD_CENTRE_ABOVE_SITE_M, PAD_HALF_WIDTH_M,
                   PAD_MARGIN_M, PREFERENCE_STEP, TABLE_GAP_M, GeomSpec, GraspOption, LabObject, choose, draw,
                   quat_matrix, register, site_band)

OPTION_STEP_M = .015                   # spacing of the grasps along a part
ROUND_LIFT_M = .001                    # a standing cylinder that caps a lying part stays this far above the table

COLORS = {'red': (.70, .18, .15), 'orange': (.85, .45, .12), 'yellow': (.88, .74, .18), 'green': (.25, .55, .28),
          'teal': (.15, .52, .55), 'blue': (.20, .34, .66), 'purple': (.45, .28, .60), 'grey': (.55, .56, .58),
          'wood': (.62, .44, .25)}


def _value(seed, key, field, low, high):
    return round(draw(seed, key, field, low, high), 4)


class OddShape(LabObject):
    """One colour and one density for the whole object; grasp options from the shapes of the part's geoms."""
    upright = False

    def rgba(self):
        return (*COLORS[self.color], 1.)

    def grasp_options(self, part):
        """Two-finger grasps of one part for a vertical approach, in the object frame.

        For every geom of the part, each way the teacher knows to hold its shape (shape_options: a box across
        either horizontal axis, a standing cylinder or a sphere across its diameter from four directions) that is
        at most MAX_PART_WIDTH_M wide, at positions OPTION_STEP_M apart along the geom with the pads
        PAD_HALF_WIDTH_M + PAD_MARGIN_M inside its ends. The grip site centres the pads on the geom's middle,
        within the part's band (site_band), and keeps the fingertips TABLE_GAP_M above the part's own bottom: the
        table, or the part it stands on. Options nearer a geom's middle are preferred (PREFERENCE_STEP per step).
        The teacher's exact check rejects any that would meet another part, an obstacle or the table.
        """
        from ..grasp_teacher import MAX_PART_WIDTH_M, shape_options

        geoms = [geom for geom in self.geoms() if geom.part == part]
        if not geoms:
            return []
        bottom = min(float(geom.aabb()[0][2]) for geom in geoms)
        lowest = max(LOWEST_SITE_M, bottom+FINGERTIP_BELOW_SITE_M+TABLE_GAP_M)
        options = []
        for geom in geoms:
            low, high = (float(value[2]) for value in geom.aabb())
            site_low, site_high = site_band(low, high)
            site_low = max(site_low, lowest)
            if site_high < site_low:
                continue
            centre = np.asarray(geom.pos, float)
            z = min(max(centre[2]-PAD_CENTRE_ABOVE_SITE_M, site_low), site_high)
            for closing, width, along, half in shape_options(geom.kind, geom.size, quat_matrix(geom.quat)):
                if width > MAX_PART_WIDTH_M:
                    continue
                usable = half-PAD_HALF_WIDTH_M-PAD_MARGIN_M
                steps = int(usable/OPTION_STEP_M+1e-9) if usable > 0 else 0
                for step in range(-steps, steps+1):
                    x, y = centre[:2]+along[:2]*step*OPTION_STEP_M
                    options.append(GraspOption(part, (round(float(x), 6), round(float(y), 6), round(float(z), 6)),
                                               tuple(round(float(v), 12) for v in closing), round(float(width), 6),
                                               round(PREFERENCE_STEP*abs(step), 6), geom.name))
        return sorted(options, key=lambda option: option.preference)


@register
@dataclass(frozen=True)
class LBlock(OddShape):
    """Two box arms lying flat at a right angle; the long arm is at least 1.6 times the short leg."""
    category: ClassVar[str] = 'l_block'
    family: ClassVar[str] = 'l_block'
    parts: ClassVar[tuple] = (('long_arm', 'long_arm', True), ('short_arm', 'short_arm', True))
    long_length_m: float = .170          # along x, the corner included
    short_length_m: float = .080         # along y, the corner included
    width_m: float = .035                # across each arm (the fingers close across it)
    height_m: float = .036
    density: float = 700.
    color: str = 'blue'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        return cls(long_length_m=_value(seed, key, 'long_length_m', .150, .200),
                   short_length_m=_value(seed, key, 'short_length_m', .070, .090),
                   width_m=_value(seed, key, 'width_m', .030, .040), height_m=_value(seed, key, 'height_m', .032, .042),
                   density=round(draw(seed, key, 'density', 500., 900.)), color=choose(seed, key, 'color', tuple(COLORS)))

    def geoms(self):
        length, short, width, height = self.long_length_m, self.short_length_m, self.width_m, self.height_m
        shift = -(short-width)/2                       # centre the footprint's y range on the origin
        leg = (short-width)/2
        return [GeomSpec('long_arm', 'box', (length/2, width/2, height/2), (0., shift, height/2), 'long_arm'),
                GeomSpec('short_arm', 'box', (width/2, leg, height/2),
                         (length/2-width/2, shift+width/2+leg, height/2), 'short_arm')]


@register
@dataclass(frozen=True)
class KnobbedBlock(OddShape):
    """A long box lying flat with a round knob standing on it, off the middle so the base can be held beside it."""
    category: ClassVar[str] = 'knobbed_block'
    family: ClassVar[str] = 'knobbed_block'
    parts: ClassVar[tuple] = (('knob', 'knob', True), ('base', 'base', True))
    base_length_m: float = .120
    base_width_m: float = .058           # the fingers close across it: at most 7 cm
    base_height_m: float = .036
    knob_diameter_m: float = .030
    knob_height_m: float = .035          # above the base
    knob_offset_m: float = .030          # along x from the base's middle
    density: float = 700.
    color: str = 'green'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        length = _value(seed, key, 'base_length_m', .100, .140)
        side = choose(seed, key, 'knob_side', (-1., 1.))
        return cls(base_length_m=length, base_width_m=_value(seed, key, 'base_width_m', .050, .065),
                   base_height_m=_value(seed, key, 'base_height_m', .032, .042),
                   knob_diameter_m=_value(seed, key, 'knob_diameter_m', .025, .035),
                   knob_height_m=_value(seed, key, 'knob_height_m', .030, .040),
                   knob_offset_m=round(side*_value(seed, key, 'knob_offset_m', .20*length, .30*length), 4),
                   density=round(draw(seed, key, 'density', 500., 900.)), color=choose(seed, key, 'color', tuple(COLORS)))

    def geoms(self):
        top = self.base_height_m
        return [GeomSpec('base', 'box', (self.base_length_m/2, self.base_width_m/2, top/2), (0., 0., top/2), 'base'),
                GeomSpec('knob', 'cylinder', (self.knob_diameter_m/2, self.knob_height_m/2),
                         (self.knob_offset_m, 0., top+self.knob_height_m/2), 'knob')]


@register
@dataclass(frozen=True)
class PegBoard(OddShape):
    """A low board with a round peg and a square peg of about the same size; which end has which is drawn. The
    board itself is too low to hold (design 3.2: 3 cm), so only the pegs are asked for."""
    category: ClassVar[str] = 'peg_board'
    family: ClassVar[str] = 'peg_board'
    parts: ClassVar[tuple] = (('round_peg', 'round_peg', True), ('square_peg', 'square_peg', True),
                              ('board', 'other', False))
    board_length_m: float = .140
    board_width_m: float = .060
    board_height_m: float = .022
    peg_size_m: float = .030             # diameter of the round peg, side of the square one
    peg_height_m: float = .040           # above the board
    peg_spacing_m: float = .080          # between the pegs' axes
    round_first: bool = True             # the round peg at -x
    density: float = 700.
    color: str = 'yellow'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        spacing = _value(seed, key, 'peg_spacing_m', .065, .090)
        return cls(board_length_m=round(spacing+_value(seed, key, 'board_margin_m', .050, .070), 4),
                   board_width_m=_value(seed, key, 'board_width_m', .050, .065),
                   board_height_m=_value(seed, key, 'board_height_m', .018, .025),
                   peg_size_m=_value(seed, key, 'peg_size_m', .026, .034),
                   peg_height_m=_value(seed, key, 'peg_height_m', .035, .045), peg_spacing_m=spacing,
                   round_first=choose(seed, key, 'round_first', (True, False)),
                   density=round(draw(seed, key, 'density', 500., 900.)), color=choose(seed, key, 'color', tuple(COLORS)))

    def geoms(self):
        top, size, height = self.board_height_m, self.peg_size_m, self.peg_height_m
        round_x = -self.peg_spacing_m/2 if self.round_first else self.peg_spacing_m/2
        return [GeomSpec('board', 'box', (self.board_length_m/2, self.board_width_m/2, top/2), (0., 0., top/2), 'board'),
                GeomSpec('round_peg', 'cylinder', (size/2, height/2), (round_x, 0., top+height/2), 'round_peg'),
                GeomSpec('square_peg', 'box', (size/2, size/2, height/2), (-round_x, 0., top+height/2), 'square_peg')]


@register
@dataclass(frozen=True)
class SteppedTower(OddShape):
    """Three square tiers, each narrower than the one below, centred on each other. The whole tower stays low
    enough for the hand to close on the bottom tier (whatever stands between the fingers keeps 1 cm below it)."""
    category: ClassVar[str] = 'stepped_tower'
    family: ClassVar[str] = 'stepped_tower'
    parts: ClassVar[tuple] = (('bottom', 'bottom_tier', True), ('middle', 'middle_tier', True),
                              ('top', 'top_tier', True))
    bottom_side_m: float = .062
    middle_side_m: float = .046
    top_side_m: float = .032
    tier_height_m: float = .031
    yaw_twist_deg: float = 0.            # the middle tier turned against the others (0 or 45)
    density: float = 700.
    color: str = 'red'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        bottom = _value(seed, key, 'bottom_side_m', .056, .066)
        middle = round(bottom-_value(seed, key, 'middle_step_m', .013, .018), 4)
        return cls(bottom_side_m=bottom, middle_side_m=middle,
                   top_side_m=round(middle-_value(seed, key, 'top_step_m', .012, .016), 4),
                   tier_height_m=_value(seed, key, 'tier_height_m', .030, .033),
                   yaw_twist_deg=choose(seed, key, 'yaw_twist_deg', (0., 0., 45.)),
                   density=round(draw(seed, key, 'density', 500., 900.)), color=choose(seed, key, 'color', tuple(COLORS)))

    def geoms(self):
        from .base import yaw_quat

        height = self.tier_height_m
        geoms = []
        for index, (name, side) in enumerate((('bottom', self.bottom_side_m), ('middle', self.middle_side_m),
                                              ('top', self.top_side_m))):
            quat = yaw_quat(self.yaw_twist_deg) if name == 'middle' else (1., 0., 0., 0.)
            geoms.append(GeomSpec(name, 'box', (side/2, side/2, height/2), (0., 0., height*(index+.5)), name, quat))
        return geoms



@register
@dataclass(frozen=True)
class RoundEndBar(OddShape):
    """A bar lying flat whose one end is rounded in plan view (a standing cylinder as wide as the bar caps it) and
    whose other end is square. The two parts are the bar's halves, the same size: only the ends tell them apart.
    The cap stands 1 mm above the table (design 3.2: no round face rests on it); the bar carries the object."""
    category: ClassVar[str] = 'round_end_bar'
    family: ClassVar[str] = 'round_end_bar'
    parts: ClassVar[tuple] = (('rounded_end', 'rounded_end', True), ('square_end', 'square_end', True))
    length_m: float = .160               # square end to the tip of the rounded end
    width_m: float = .035
    height_m: float = .036
    density: float = 700.
    color: str = 'teal'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        return cls(length_m=_value(seed, key, 'length_m', .140, .180), width_m=_value(seed, key, 'width_m', .030, .040),
                   height_m=_value(seed, key, 'height_m', .032, .040),
                   density=round(draw(seed, key, 'density', 500., 900.)), color=choose(seed, key, 'color', tuple(COLORS)))

    def geoms(self):
        length, width, height = self.length_m, self.width_m, self.height_m
        start, cap = -length/2, length/2-width/2          # the square end; the cap's axis (+x end)
        middle = (start+cap)/2
        return [GeomSpec('square_end', 'box', ((middle-start)/2, width/2, height/2), ((start+middle)/2, 0., height/2),
                         'square_end'),
                GeomSpec('rounded_end', 'box', ((cap-middle)/2, width/2, height/2), ((middle+cap)/2, 0., height/2),
                         'rounded_end'),
                GeomSpec('rounded_cap', 'cylinder', (width/2, (height-ROUND_LIFT_M)/2),
                         (cap, 0., ROUND_LIFT_M+(height-ROUND_LIFT_M)/2), 'rounded_end')]


@register
@dataclass(frozen=True)
class StepBlock(OddShape):
    """Two boxes side by side along x, as wide as each other: a low step and a high step at least 2.5 cm taller."""
    category: ClassVar[str] = 'step_block'
    family: ClassVar[str] = 'step_block'
    parts: ClassVar[tuple] = (('low_step', 'low_step', True), ('high_step', 'high_step', True))
    low_length_m: float = .070
    high_length_m: float = .060
    width_m: float = .052                # the fingers close across it: at most 7 cm
    low_height_m: float = .035
    high_height_m: float = .068
    density: float = 700.
    color: str = 'orange'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        return cls(low_length_m=_value(seed, key, 'low_length_m', .060, .080),
                   high_length_m=_value(seed, key, 'high_length_m', .050, .070),
                   width_m=_value(seed, key, 'width_m', .045, .060),
                   low_height_m=_value(seed, key, 'low_height_m', .032, .038),
                   high_height_m=_value(seed, key, 'high_height_m', .063, .075),
                   density=round(draw(seed, key, 'density', 500., 900.)), color=choose(seed, key, 'color', tuple(COLORS)))

    def geoms(self):
        low, high, width = self.low_length_m, self.high_length_m, self.width_m
        start = -(low+high)/2
        return [GeomSpec('low_step', 'box', (low/2, width/2, self.low_height_m/2), (start+low/2, 0., self.low_height_m/2),
                         'low_step'),
                GeomSpec('high_step', 'box', (high/2, width/2, self.high_height_m/2),
                         (start+low+high/2, 0., self.high_height_m/2), 'high_step')]


@register
@dataclass(frozen=True)
class PostBoard(OddShape):
    """A low board with two round posts of the same thickness, a tall one and a short one; which end has which is
    drawn. The board is too low to hold (design 3.2), so only the posts are asked for."""
    category: ClassVar[str] = 'post_board'
    family: ClassVar[str] = 'post_board'
    parts: ClassVar[tuple] = (('tall_post', 'tall_post', True), ('short_post', 'short_post', True),
                              ('board', 'other', False))
    board_length_m: float = .150
    board_width_m: float = .058
    board_height_m: float = .022
    post_diameter_m: float = .030
    tall_height_m: float = .062          # above the board
    short_height_m: float = .035
    post_spacing_m: float = .080         # between the posts' axes
    tall_first: bool = True              # the tall post at -x
    density: float = 700.
    color: str = 'purple'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        spacing = _value(seed, key, 'post_spacing_m', .065, .090)
        return cls(board_length_m=round(spacing+_value(seed, key, 'board_margin_m', .050, .070), 4),
                   board_width_m=_value(seed, key, 'board_width_m', .050, .065),
                   board_height_m=_value(seed, key, 'board_height_m', .018, .025),
                   post_diameter_m=_value(seed, key, 'post_diameter_m', .026, .034),
                   tall_height_m=_value(seed, key, 'tall_height_m', .058, .070),
                   short_height_m=_value(seed, key, 'short_height_m', .032, .038), post_spacing_m=spacing,
                   tall_first=choose(seed, key, 'tall_first', (True, False)),
                   density=round(draw(seed, key, 'density', 500., 900.)), color=choose(seed, key, 'color', tuple(COLORS)))

    def geoms(self):
        top, radius = self.board_height_m, self.post_diameter_m/2
        tall_x = -self.post_spacing_m/2 if self.tall_first else self.post_spacing_m/2
        return [GeomSpec('board', 'box', (self.board_length_m/2, self.board_width_m/2, top/2), (0., 0., top/2), 'board'),
                GeomSpec('tall_post', 'cylinder', (radius, self.tall_height_m/2), (tall_x, 0., top+self.tall_height_m/2),
                         'tall_post'),
                GeomSpec('short_post', 'cylinder', (radius, self.short_height_m/2),
                         (-tall_x, 0., top+self.short_height_m/2), 'short_post')]


@register
@dataclass(frozen=True)
class TBlock(OddShape):
    """The held-out C1 category: a stem lying flat (the long arm) with a crossbar across one end (the short arm),
    the L-shaped block's part words on another shape. The crossbar is long enough that a finger closing on it beside
    the stem stays clear of the stem; the stem is at least 1.6 times the crossbar."""
    category: ClassVar[str] = 't_block'
    family: ClassVar[str] = 't_block'
    parts: ClassVar[tuple] = (('long_arm', 'long_arm', True), ('short_arm', 'short_arm', True))
    stem_length_m: float = .205          # along x, the crossbar's width included
    crossbar_length_m: float = .115      # along y
    width_m: float = .033                # of both bars
    height_m: float = .036
    density: float = 700.
    color: str = 'green'

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        return cls(stem_length_m=_value(seed, key, 'stem_length_m', .195, .215),
                   crossbar_length_m=_value(seed, key, 'crossbar_length_m', .110, .120),
                   width_m=_value(seed, key, 'width_m', .030, .036), height_m=_value(seed, key, 'height_m', .032, .040),
                   density=round(draw(seed, key, 'density', 500., 900.)), color=choose(seed, key, 'color', tuple(COLORS)))

    def geoms(self):
        stem, cross, width, height = self.stem_length_m, self.crossbar_length_m, self.width_m, self.height_m
        start, joint = -stem/2, stem/2-width                # the stem runs from start to the crossbar's inner side
        return [GeomSpec('long_arm', 'box', ((joint-start)/2, width/2, height/2), ((start+joint)/2, 0., height/2),
                         'long_arm'),
                GeomSpec('short_arm', 'box', (width/2, cross/2, height/2), (stem/2-width/2, 0., height/2), 'short_arm')]

# C2: a random cluster of blocks on a base. The kinds on top are all different, so each part's name (its kind)
# is unique within the object by construction; the design's general rule (2.2: size and position words, a name used
# only where it picks out one part) is for clusters that repeat a kind and is not drawn here yet.
TOP_KINDS = ('ball', 'round_post', 'square_post', 'cube')
BALL_NECK_M = .015                     # the ball stands on a short neck, so the fingers reach below its middle
BALL_NECK_RADIUS_M = .006


@register
@dataclass(frozen=True)
class BlockCluster(OddShape):
    """A box base lying flat with two or three pieces: different kinds on its two top slots (near its ends) and
    perhaps an arm lying beside it. Instructions call it "the object"; its parts are named by their kind."""
    category: ClassVar[str] = 'block_cluster'
    family: ClassVar[str] = 'block_cluster'
    base_length_m: float = .140
    base_width_m: float = .055
    base_height_m: float = .036
    top_kinds: tuple = ('ball', 'cube')          # (at -x, at +x); '' leaves a slot empty
    piece_size_m: tuple = (.032, .032)           # diameter or side of each top piece
    piece_height_m: tuple = (.047, .032)         # height above the base (a ball's: its neck and diameter)
    side_arm_m: tuple = ()                       # (length beyond the base, width) of an arm along +y, or none
    density: float = 700.
    color: str = 'purple'

    @property
    def parts(self):
        kinds = [kind for kind in self.top_kinds if kind]
        return tuple((kind, kind, True) for kind in kinds)+((('side_arm', 'side_arm', True),) if self.side_arm_m else ()) \
            + (('base', 'base', True),)

    @classmethod
    def sample(cls, key, seed=OBJECT_SEED):
        first = choose(seed, key, 'first_kind', TOP_KINDS)
        second = choose(seed, key, 'second_kind', tuple(kind for kind in TOP_KINDS if kind != first))
        side = choose(seed, key, 'side_arm', (True, False))
        kinds = (first, second) if side or draw(seed, key, 'both_on_top', 0., 1.) < .7 else (first, '')
        sizes, heights = [], []
        for index, kind in enumerate(kinds):
            size = _value(seed, key, f'size_{index}', .026, .034) if kind != 'cube' else \
                _value(seed, key, f'size_{index}', .030, .036)
            sizes.append(size)
            heights.append(size+BALL_NECK_M if kind == 'ball' else size if kind == 'cube'
                           else _value(seed, key, f'height_{index}', .045, .060))
        arm = (_value(seed, key, 'arm_length_m', .040, .060), _value(seed, key, 'arm_width_m', .028, .034)) if side else ()
        return cls(base_length_m=_value(seed, key, 'base_length_m', .130, .160),
                   base_width_m=_value(seed, key, 'base_width_m', .045, .065),
                   base_height_m=_value(seed, key, 'base_height_m', .032, .040), top_kinds=kinds,
                   piece_size_m=tuple(sizes), piece_height_m=tuple(heights), side_arm_m=arm,
                   density=round(draw(seed, key, 'density', 500., 900.)), color=choose(seed, key, 'color', tuple(COLORS)))

    def geoms(self):
        top = self.base_height_m
        slot = self.base_length_m/2-.025
        geoms = [GeomSpec('base', 'box', (self.base_length_m/2, self.base_width_m/2, top/2), (0., 0., top/2), 'base')]
        for x, kind, size, height in zip((-slot, slot), self.top_kinds, self.piece_size_m, self.piece_height_m):
            if kind == 'ball':                      # the neck belongs to the ball: touching it is touching the ball
                geoms.append(GeomSpec('ball_neck', 'cylinder', (BALL_NECK_RADIUS_M, BALL_NECK_M/2),
                                      (x, 0., top+BALL_NECK_M/2), kind))
                geoms.append(GeomSpec(kind, 'sphere', (size/2,), (x, 0., top+BALL_NECK_M+size/2), kind))
            elif kind == 'round_post':
                geoms.append(GeomSpec(kind, 'cylinder', (size/2, height/2), (x, 0., top+height/2), kind))
            elif kind in ('square_post', 'cube'):
                geoms.append(GeomSpec(kind, 'box', (size/2, size/2, height/2), (x, 0., top+height/2), kind))
        if self.side_arm_m:
            length, width = self.side_arm_m
            geoms.append(GeomSpec('side_arm', 'box', (width/2, length/2, top/2),
                                  (0., self.base_width_m/2+length/2, top/2), 'side_arm'))
        return geoms
