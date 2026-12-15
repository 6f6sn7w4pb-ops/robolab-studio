"""Data plan v2 for the new generator: scenes, paired instructions, splits, reserves and a leak audit
(docs/DATA_GENERATOR_DESIGN.md sections 6 and 7; phase A0-4).

Pure data with NumPy only. Every choice is a SHA-256 uniform of (seed, key, field), so a plan is the same on
any machine and its digest identifies it. The plan says what to record; the builder records it.

- Categories carry the noun used in instructions (design decision 7: category names) and their askable
  part types. Phase A0 has one category, the stepped bar, with its three shape families all for training;
  the held-out category and held-out part-type splits are planned the same way once phase A adds objects.
- Paired design: a scene yields one case per askable part (two at most, rotating when there are more),
  with the same template and the same name style, so only the part word differs.
- Test scenes alternate seen and held-out phrasing. Held-out phrasing is a held-out template with the part's
  held-out synonym where it has one; neither appears in training or validation.
- Every (category, family, split) group gets reserve scenes after its planned ones (20%, at least 3). The
  builder records planned scenes in order and replaces a scene the teacher cannot grasp (some grasps near the
  robot table are impossible) with the next reserve, so the dataset stays reproducible. One reserve in a
  10-scene group was not enough in the first a0 collection.
- The generic teacher picks corrections from the case id, so the plan already knows which cases get one.

Phase A5 adds the plans of the ten categories (design 3.4), LAB_PLANS:
- 'lab_test' holds the three test splits and the blocked controls; it is collected first and never changes.
  'lab_2k' holds the 2,000 training and 120 validation episodes; a later 5,000-episode plan keeps its keys.
  A development plan is checked against the test plan: no object instance or layout appears in both.
- Objects group by category (a mug's family is drawn with the instance); the stepped bar keeps its three
  families. Test splits plan seen and held-out phrasing as separate groups, so a scene the teacher cannot
  grasp is replaced by a reserve with the same phrasing and every cell keeps its size.
- Reserves follow the share of scenes the teacher completed in the phase A acceptance runs (SCENE_YIELD): enough
  that a group falls short with probability below 1 - RESERVE_CONFIDENCE. Reserves are recorded only when needed.
- The legacy plans ('a0', 'smoke') are the stepped bar alone and stay byte for byte as they were.

Phase C (docs/DATA_GENERATOR_DESIGN_BC.md 4) adds the odd shapes: 'lab_c' (their training and validation episodes;
with lab_2k, kept as it is, the 5,000-episode set) and 'lab_test_c' (their new-instance and held-out-category tests).
A block cluster is asked only for parts it has (offered_parts). Their part words and scene yields live in tables of
their own, recorded only by plans that use them, so the plans already collected keep their digests.
"""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import itertools
import json
import math

import numpy as np

from .grasp_teacher import correction_settings
from .lab_sampling import (LAB_SCENE_SEED, SamplingSettings, keep_out_clearance, sample_lab_scene,
                           sample_object_scene)
from .lab_scene import LabObstacle
from .p4_dataset import uniform

PLAN_SCHEMA = 'robolab.lab_dataset_plan.v2'
SPLITS = ('train', 'validation', 'test_instance', 'test_category', 'test_part')
DEV_SPLITS = ('train', 'validation')
TEST_SPLITS = ('test_instance', 'test_category', 'test_part')
RESERVE_SHARE = .2
RESERVE_MIN = 3

# Design section 7: English only; templates and part names split into seen and held-out sets.
TEMPLATES = {
    'seen': ('Pick up the {object} by its {part}.',
             'Grasp the {part} of the {object} and lift it.',
             'Lift the {object} by holding its {part}.'),
    'held_out': ('Take hold of the {object} at the {part} and raise it.',
                 'Raise the {object}, gripping it by the {part}.'),
}
# part type -> (seen names, held-out synonyms). The first seen name is the default.
PART_NAMES = {
    'thick': (('thick end', 'thicker end'), ('wider end', 'bulkier end')),
    'thin': (('thin end', 'thinner end'), ('narrower end', 'slimmer end')),
    'handle': (('handle',), ('grip',)),
    'body': (('body',), ()),
    'head': (('head',), ()),
    'cap': (('cap',), ('lid',)),
    'neck': (('neck',), ()),
    'rim': (('rim',), ('lip',)),
}
# Phase C part types (DATA_GENERATOR_DESIGN_BC.md 2.3), kept apart from PART_NAMES: a plan without phase C
# categories records PART_NAMES alone, as before, so the digests of the plans already collected (a0, lab_test,
# lab_2k) stay the same; a plan with phase C categories records both (plan_part_names).
PART_NAMES_C = {
    'long_arm': (('long arm', 'longer arm'), ('long leg',)),
    'short_arm': (('short arm', 'shorter arm'), ('short leg',)),
    'knob': (('knob',), ('nub',)),
    'base': (('base',), ('bottom block',)),
    'round_peg': (('round peg',), ('cylindrical peg',)),
    'square_peg': (('square peg',), ('box-shaped peg',)),
    'top_tier': (('top tier',), ('top level',)),
    'middle_tier': (('middle tier',), ('middle level',)),
    'bottom_tier': (('bottom tier',), ('bottom level',)),
    'rounded_end': (('rounded end', 'round end'), ('curved end',)),
    'square_end': (('square end', 'flat end'), ('squared-off end',)),
    'low_step': (('low step', 'lower step'), ('shorter step',)),
    'high_step': (('high step', 'higher step'), ('taller step',)),
    'tall_post': (('tall post', 'taller post'), ('high post',)),
    'short_post': (('short post', 'shorter post'), ('low post',)),
    'ball': (('ball',), ('sphere',)),
    'round_post': (('round post',), ('cylindrical post',)),
    'square_post': (('square post',), ('box-shaped post',)),
    'cube': (('cube',), ('cubic block',)),
    'side_arm': (('side arm',), ('side branch',)),
}
ALL_PART_NAMES = {**PART_NAMES, **PART_NAMES_C}
HELD_OUT_PART_TYPES = ('rim',)          # design 3.5: never asked in training or validation
# Templates that would repeat a part name ('Raise the mug, gripping it by the grip.') are not used with it.
TEMPLATE_AVOIDS = {'Raise the {object}, gripping it by the {part}.': ('grip',)}


@dataclass(frozen=True)
class Category:
    name: str
    noun: str                           # what instructions call it (design decision 7)
    families: tuple
    held_out: bool                      # a whole held-out category (test_category only)
    askable: tuple                      # part types asked in training-type splits
    held_out_parts: tuple = ()          # part types asked only in test_part


CATEGORIES = {
    'stepped_bar': Category('stepped_bar', 'bar', ('box_step', 'cylinder_step', 'ellipsoid_step'), False,
                            ('thick', 'thin')),
    # Design 3.4: parametric objects (robolab.objects). They group by category, so no families here.
    'mug': Category('mug', 'mug', (), False, ('handle', 'body'), ('rim',)),
    'tumbler': Category('tumbler', 'tumbler', (), False, ('body',), ('rim',)),
    'bottle': Category('bottle', 'bottle', (), False, ('cap', 'neck')),
    'hammer': Category('hammer', 'hammer', (), False, ('handle', 'head')),
    'frying_pan': Category('frying_pan', 'frying pan', (), False, ('handle',)),
    'flashlight': Category('flashlight', 'flashlight', (), False, ('head', 'handle')),
    'spray_can': Category('spray_can', 'spray can', (), True, ('cap', 'body')),
    'saucepan': Category('saucepan', 'saucepan', (), True, ('handle',)),
    'dumbbell': Category('dumbbell', 'dumbbell', (), True, ('handle',)),
    # Phase C (DATA_GENERATOR_DESIGN_BC.md): odd shapes whose parts are named by geometry. The T-shaped block is the
    # held-out C category; its part words are the L-shaped block's. The block cluster (C2) is "the object"; the parts
    # one cluster offers are those of its pieces.
    'l_block': Category('l_block', 'L-shaped block', (), False, ('long_arm', 'short_arm')),
    'knobbed_block': Category('knobbed_block', 'knobbed block', (), False, ('knob', 'base')),
    'peg_board': Category('peg_board', 'peg board', (), False, ('round_peg', 'square_peg')),
    'stepped_tower': Category('stepped_tower', 'stepped tower', (), False, ('top_tier', 'middle_tier', 'bottom_tier')),
    'round_end_bar': Category('round_end_bar', 'rod', (), False, ('rounded_end', 'square_end')),
    'step_block': Category('step_block', 'step block', (), False, ('low_step', 'high_step')),
    'post_board': Category('post_board', 'post board', (), False, ('tall_post', 'short_post')),
    't_block': Category('t_block', 'T-shaped block', (), True, ('long_arm', 'short_arm')),
    'block_cluster': Category('block_cluster', 'object', (), False,
                              ('ball', 'round_post', 'square_post', 'cube', 'side_arm', 'base')),
}
PHASE_C_CATEGORIES = frozenset({'l_block', 'knobbed_block', 'peg_board', 'stepped_tower', 'round_end_bar', 'step_block',
                                'post_board', 't_block', 'block_cluster'})

# Scenes per (category, family, split) for the named plans. 'a0' exercises the whole pipeline with the
# stepped bar only; the 2,000-episode plan follows once phase A adds the other categories.
PLAN_COUNTS = {
    'a0': {'train': 30, 'validation': 4, 'test_instance': 10},
    'smoke': {'train': 2, 'validation': 1, 'test_instance': 2},     # a few minutes, for pipeline checks
}
# Phase A5 plans: scenes per (category, split) group, the stepped bar's per family. A test split's count is
# split evenly into a seen and a held-out phrasing group. Design 6.1: 2,000 training episodes, about the same
# number per category (a scene asks two parts, the tumbler and the frying pan one), and 120 validation episodes.
# Design 6.2: test_instance 120, test_category 240 (80 per category) and test_part 120 (rim of mugs and tumblers).
# Phase C training categories (the T-shaped block is the held-out one), in plan order.
C_TRAINING = ('l_block', 'knobbed_block', 'peg_board', 'stepped_tower', 'round_end_bar', 'step_block', 'post_board',
              'block_cluster')
LAB_PLANS = {
    'lab_test': {
        'stepped_bar': {'test_instance': 2},
        'mug': {'test_instance': 8, 'test_part': 60},
        'tumbler': {'test_instance': 22, 'test_part': 60},
        'bottle': {'test_instance': 8},
        'hammer': {'test_instance': 8},
        'frying_pan': {'test_instance': 22},
        'flashlight': {'test_instance': 8},
        'spray_can': {'test_category': 40},
        'saucepan': {'test_category': 80},
        'dumbbell': {'test_category': 80},
    },
    'lab_2k': {
        'stepped_bar': {'train': 48, 'validation': 3},
        'mug': {'train': 143, 'validation': 9},
        'tumbler': {'train': 284, 'validation': 15},
        'bottle': {'train': 143, 'validation': 9},
        'hammer': {'train': 143, 'validation': 9},
        'frying_pan': {'train': 284, 'validation': 15},
        'flashlight': {'train': 143, 'validation': 9},
    },
    'smoke_lab': {                          # every category through the whole pipeline in a few minutes
        'stepped_bar': {'train': 1},
        'mug': {'train': 1, 'test_part': 2},
        'tumbler': {'train': 1, 'validation': 1, 'test_part': 2},
        'bottle': {'train': 1},
        'hammer': {'train': 1, 'test_instance': 2},
        'frying_pan': {'train': 1},
        'flashlight': {'train': 1},
        'spray_can': {'test_category': 2},
        'saucepan': {'test_category': 2},
        'dumbbell': {'test_category': 2},
    },
    # Phase C (DATA_GENERATOR_DESIGN_BC.md 4). lab_c holds the odd shapes' training and validation episodes; with
    # lab_2k, kept as it is, it makes the 5,000-episode set, joined at the LeRobot stage. A scene asks two parts:
    # 188 scenes give each of the eight training categories 376 episodes (3,008 in all), 9 scenes 18 validation
    # episodes (144). lab_test_c: 16 new-instance episodes per training category (128: equal for every category,
    # which 120 in pairs is not) and 120 of the held-out T-shaped block (60 scenes, both parts).
    'lab_c': {name: {'train': 188, 'validation': 9} for name in C_TRAINING},
    'lab_test_c': {**{name: {'test_instance': 8} for name in C_TRAINING}, 't_block': {'test_category': 60}},
    'smoke_lab_c': {**{name: {'train': 1} for name in C_TRAINING},       # every phase C category in a few minutes
                    'l_block': {'train': 1, 'validation': 1, 'test_instance': 2}, 't_block': {'test_category': 2}},
}
# development plan -> the test plan it must not share instances with
TEST_PLAN = {'lab_2k': 'lab_test', 'lab_c': 'lab_test_c'}
# Share of scenes whose every case the teacher completed in the phase A acceptance runs (200 scenes per part,
# the product over a scene's parts; the stepped bar from the a0 collection), lowered by about five points.
SCENE_YIELD = {'stepped_bar': .85, 'mug': .75, 'tumbler': .90, 'bottle': .90, 'hammer': .85, 'frying_pan': .90,
               'flashlight': .70, 'spray_can': .90, 'saucepan': .90, 'dumbbell': .85}
RIM_YIELD = .90                         # mug rim 99.5%, tumbler rim 100%
# Phase C: a conservative 0.70 (user, 2026-12-15). lab_c and lab_test_c are collected unattended right after the
# acceptance runs, with no way to feed their rates back, and a reserve scene is recorded only when needed, so a
# generous reserve costs nothing. Kept apart from SCENE_YIELD so that the plans already collected record it as it
# was (plan_scene_yield).
SCENE_YIELD_C = {name: .70 for name in C_TRAINING+('t_block',)}
RESERVE_CONFIDENCE = .999
PART_CENTRED_M = .01                    # a part centred this close to the footprint's middle takes the object's heading
BALANCE_MIN_EPISODES = 40               # direction balance is checked for groups at least this large
CONTROL_CASES = (('box_step', 'thin'), ('box_step', 'thick'), ('cylinder_step', 'thin'), ('ellipsoid_step', 'thick'))


@dataclass(frozen=True)
class LabCase:
    case_id: str
    scene: object                       # robolab.lab_scene.LabScene
    category: str
    part: str                           # requested part type
    instruction_en: str
    phrasing: str                       # 'seen' or 'held_out'
    template: str
    part_name: str
    role: str = 'planned'               # 'planned' or 'reserve'
    expected: str = 'success'           # 'success' or 'blocked_failure'
    correction_planned: bool = False

    @property
    def split(self):
        return self.scene.split

    @property
    def instruction_zh(self):
        return ''                       # design section 7: English only

    @property
    def instruction(self):
        return dict(part=self.part, en=self.instruction_en, phrasing=self.phrasing, template=self.template,
                    part_name=self.part_name)

    def describe(self):
        return dict(case_id=self.case_id, scene=asdict(self.scene), category=self.category, part=self.part,
                    split=self.split, family=self.scene.family, instruction=self.instruction, role=self.role,
                    expected=self.expected, correction_planned=self.correction_planned,
                    shape_id=shape_id(self.scene), layout_id=layout_id(self.scene))


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def shape_id(scene):
    if hasattr(scene, 'target'):
        return canonical_digest([scene.category, scene.family, asdict(scene.target)])
    return canonical_digest([scene.family, asdict(scene.bar)])


def layout_id(scene):
    return canonical_digest([scene.x_from_base_m, scene.y_m, scene.yaw_deg,
                             [asdict(obstacle) for obstacle in scene.obstacles]])


def part_heading_deg(scene, part):
    """World direction of a part, degrees. A stepped bar's from the bar's origin (thick end at the local -x). An
    object's from the middle of its footprint to the centre of the part's geoms, or the object's own +x when the
    part is centred (within PART_CENTRED_M: a tumbler's body, a bottle's cap, a dumbbell's grip)."""
    if not hasattr(scene, 'target'):
        return (scene.yaw_deg+(180. if part == 'thick' else 0.)) % 360.
    target = scene.target
    names = {name for name, part_type, _ in target.parts if part_type == part}
    geoms = [geom for geom in target.geoms() if geom.part in names]
    volumes = np.array([geom.volume() for geom in geoms])
    centre = volumes @ np.array([geom.pos for geom in geoms], float)/volumes.sum()
    low, high = target.bounds()
    offset = centre[:2]-(low[:2]+high[:2])/2
    local = math.degrees(math.atan2(offset[1], offset[0])) if math.hypot(*offset) >= PART_CENTRED_M else 0.
    return (scene.yaw_deg+local) % 360.


def sector(scene, part):
    return int(part_heading_deg(scene, part)//90)


def case_id(key, part):
    return f"{key.replace('/', '-')}_{part}"


def plan_part_names(categories):
    """The part names a plan records: PART_NAMES, and PART_NAMES_C as well if it uses a phase C category."""
    return ALL_PART_NAMES if set(categories) & PHASE_C_CATEGORIES else PART_NAMES


def _names(part, phrasing):
    seen, held_out = ALL_PART_NAMES[part]
    return held_out if phrasing == 'held_out' and held_out else seen


def scene_cases(seed, category, scene, parts, phrasing, role):
    """One case per part, sharing the template and the name style (only the part word differs)."""
    style = uniform(seed, scene.scene_id, 'name_style', 0, 1)
    chosen = {}
    for part in parts:
        names = _names(part, phrasing)
        chosen[part] = names[min(int(style*len(names)), len(names)-1)]
    pool = [template for template in TEMPLATES[phrasing]
            if not set(TEMPLATE_AVOIDS.get(template, ())) & set(chosen.values())]
    template = pool[min(int(uniform(seed, scene.scene_id, 'template', 0, len(pool))), len(pool)-1)]
    cases = []
    for part in parts:
        name = chosen[part]
        identifier = case_id(scene.scene_id, part)
        cases.append(LabCase(identifier, scene, category.name, part,
                             template.format(object=category.noun, part=name), phrasing, template, name, role,
                             correction_planned=correction_settings(identifier) is not None))
    return cases


def _paired_parts(category, split, index, askable=None):
    if split == 'test_part':
        return category.held_out_parts[:1]
    askable = category.askable if askable is None else askable
    if len(askable) <= 2:
        return askable
    first = index % len(askable)
    return (askable[first], askable[(first+1) % len(askable)])


def _wanted_splits(category, counts):
    for split, count in counts.items():
        if split == 'test_category' and not category.held_out:
            continue
        if split != 'test_category' and category.held_out:
            continue
        if split == 'test_part' and not category.held_out_parts:
            continue
        yield split, count


@lru_cache(maxsize=None)
def reserve_count(planned, scene_yield, confidence=RESERVE_CONFIDENCE):
    """Fewest reserve scenes (at least RESERVE_MIN) with which `planned` usable scenes are found with probability
    `confidence`, when each scene is usable with probability `scene_yield`."""
    for reserves in itertools.count(RESERVE_MIN):
        total = planned+reserves
        enough = math.fsum(math.comb(total, k)*scene_yield**k*(1-scene_yield)**(total-k)
                           for k in range(planned, total+1))
        if enough >= confidence:
            return reserves


def scene_yield(category, split):
    if split == 'test_part':
        return RIM_YIELD
    return SCENE_YIELD[category.name] if category.name in SCENE_YIELD else SCENE_YIELD_C[category.name]


def plan_scene_yield(categories):
    """The scene yields a plan records: SCENE_YIELD, and SCENE_YIELD_C as well if it uses a phase C category."""
    return {**SCENE_YIELD, **SCENE_YIELD_C} if set(categories) & PHASE_C_CATEGORIES else SCENE_YIELD


def offered_parts(category, scene):
    """The category's askable part types that the scene's object has: a block cluster has some of its kinds;
    every other object has them all."""
    target = getattr(scene, 'target', None)
    if target is None:                                  # the stepped bar's scenes
        return category.askable
    have = {part.part_type for part in target.part_table().parts if part.graspable}
    parts = tuple(part for part in category.askable if part in have)
    if not parts:
        raise ValueError(f'{scene.scene_id}: the object has none of the askable parts of {category.name}')
    return parts


def group_prefixes(category, split, phrasing):
    """Scene key prefixes of one (category, split, phrasing) group: one per stepped-bar family."""
    middle = f'{split}/{phrasing}' if split in TEST_SPLITS else split
    return [f'{category.name}/{family}/{middle}' for family in category.families] or [f'{category.name}/{middle}']


def lab_plan_cases(name, seed=LAB_SCENE_SEED, settings=SamplingSettings()):
    """Cases (planned and reserve) and controls of a phase A5 plan (LAB_PLANS)."""
    cases = []
    for category_name, splits in LAB_PLANS[name].items():
        category = CATEGORIES[category_name]
        for split, count in splits.items():
            phrasings = ('seen', 'held_out') if split in TEST_SPLITS else ('seen',)
            if count % len(phrasings):
                raise ValueError(f'{name}: {category_name}/{split} must split evenly into seen and held-out phrasing')
            planned = count//len(phrasings)
            total = planned+reserve_count(planned, scene_yield(category, split))
            for phrasing in phrasings:
                for prefix in group_prefixes(category, split, phrasing):
                    for index in range(total):
                        key = f'{prefix}/{index}'
                        held_out = phrasing == 'held_out'
                        if category.families:
                            scene = sample_lab_scene(key, prefix.split('/')[1], split, seed=seed, settings=settings,
                                                     held_out_phrasing=held_out)
                        else:
                            scene = sample_object_scene(key, category.name, split, seed=seed, settings=settings,
                                                        held_out_phrasing=held_out)
                        parts = _paired_parts(category, split, index, offered_parts(category, scene))
                        cases += scene_cases(seed, category, scene, parts, phrasing,
                                             'planned' if index < planned else 'reserve')
    tests = any(split in TEST_SPLITS for splits in LAB_PLANS[name].values() for split in splits)
    return cases, blocked_controls(seed, settings) if tests else []


def plan_cases(name='a0', seed=LAB_SCENE_SEED, settings=SamplingSettings(), counts=None):
    """Cases (planned and reserve) and controls of a named plan."""
    if name in LAB_PLANS:
        return lab_plan_cases(name, seed, settings)
    counts = counts or PLAN_COUNTS[name]
    cases = []
    for category in (CATEGORIES['stepped_bar'],):           # the legacy plans
        for family in category.families:
            for split, count in _wanted_splits(category, counts):
                reserves = max(RESERVE_MIN, math.ceil(count*RESERVE_SHARE))
                for index in range(count+reserves):
                    key = f'{category.name}/{family}/{split}/{index}'
                    phrasing = 'held_out' if split in TEST_SPLITS and index % 2 else 'seen'
                    scene = sample_lab_scene(key, family, split, seed=seed, settings=settings,
                                             held_out_phrasing=phrasing == 'held_out')
                    cases += scene_cases(seed, category, scene, _paired_parts(category, split, index), phrasing,
                                         'planned' if index < count else 'reserve')
    return cases, blocked_controls(seed, settings)


def blocked_controls(seed=LAB_SCENE_SEED, settings=SamplingSettings()):
    """Expected-failure controls: a tall box right beside the aimed part, inside the finger sweep. The
    scene keeps its sampled pose; a key whose box would leave the table or the picture moves to the next."""
    from .lab_sampling import scene_report

    category = CATEGORIES['stepped_bar']
    clear = replace(settings, obstacle_count_weights=(1., 0., 0.))
    controls = []
    for index, (family, part) in enumerate(CONTROL_CASES):
        for attempt in range(50):
            key = f'{category.name}/{family}/control/{index}'+(f'.{attempt}' if attempt else '')
            base = sample_lab_scene(key, family, 'control', seed=seed, settings=clear)
            bar = base.bar
            side = -1 if part == 'thick' else 1
            width = bar.thick_width_m if part == 'thick' else bar.thin_width_m
            half = (.022, .022, .048)
            turn = math.radians(base.yaw_deg)
            along, across = side*bar.segment_length_m/2, width/2+.013+half[1]
            x = round(base.x_from_base_m+math.cos(turn)*along-math.sin(turn)*across, 4)
            y = round(base.y_m+math.sin(turn)*along+math.cos(turn)*across, 4)
            scene = replace(base, obstacles=(LabObstacle(x, y, base.yaw_deg, half),))
            placed = scene_report(scene)['obstacles'][0]
            if placed['on_table'] and placed['in_view']:
                break
        else:
            raise ValueError(f'no control layout for {family}/{part}')
        case = scene_cases(seed, category, scene, (part,), 'seen', 'planned')[0]
        controls.append(replace(case, expected='blocked_failure'))
    return controls


def unbalanced(counts):
    """A part's training directions (episodes per quarter) are unbalanced when the emptiest quarter holds under
    10 % of them and fewer than chance explains: three standard deviations below a quarter. A small group, such as
    one kind of a block cluster's pieces (about 55 episodes), scatters more than the phase A parts (140 and more),
    for which the 10 % rule alone decides as before."""
    total = sum(counts)
    if total < BALANCE_MIN_EPISODES:
        return False
    return min(counts) < .1*total and min(counts) < total/4-3*math.sqrt(total*3/16)


def audit_plan(cases, controls=()):
    """Reject plans that leak held-out categories, part types, phrasing or instances into development data,
    and report the distributions to check by eye."""
    by_scene = {}
    for case in cases:
        if case.split not in SPLITS:
            raise ValueError('Unknown split: '+case.split)
        if case.expected != 'success' or case.role not in ('planned', 'reserve'):
            raise ValueError('Plan cases must be ordinary planned or reserve demonstrations')
        by_scene.setdefault(case.scene.scene_id, []).append(case)
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError('Duplicate case id')
    for scene_id, group in by_scene.items():
        first = group[0]
        if any(case.scene != first.scene or case.template != first.template or case.phrasing != first.phrasing
               or case.role != first.role or case.category != first.category for case in group):
            raise ValueError('Paired cases differ in scene, template, phrasing or role: '+scene_id)
        if len({case.part for case in group}) != len(group):
            raise ValueError('A scene asks the same part twice: '+scene_id)
    scenes = [group[0].scene for group in by_scene.values()]
    if len({shape_id(scene) for scene in scenes}) != len(scenes):
        raise ValueError('Duplicate object instance across scenes')
    if len({layout_id(scene) for scene in scenes}) != len(scenes):
        raise ValueError('Duplicate layout across scenes')

    held_out_names = {name for seen, held in ALL_PART_NAMES.values() for name in held}
    held_out_templates = set(TEMPLATES['held_out'])
    held_out_nouns = {category.noun for category in CATEGORIES.values() if category.held_out}
    for case in cases:
        category = CATEGORIES.get(case.category)
        if category is None:
            raise ValueError('Unknown category: '+case.category)
        if case.split in DEV_SPLITS or case.split == 'test_instance':
            if category.held_out:
                raise ValueError('Held-out category outside test_category: '+case.case_id)
            if case.part in HELD_OUT_PART_TYPES:
                raise ValueError('Held-out part type outside test_part: '+case.case_id)
        if case.split in DEV_SPLITS:
            words = case.instruction_en.lower()
            if (case.phrasing != 'seen' or case.template in held_out_templates or case.part_name in held_out_names
                    or any(name in words for name in held_out_names)
                    or any(name in words for part in HELD_OUT_PART_TYPES for name in sum(PART_NAMES[part], ()))):
                raise ValueError('Held-out phrasing or part leaks into development data: '+case.case_id)
            if any(noun in words for noun in held_out_nouns):
                raise ValueError('A held-out category name leaks into development data: '+case.case_id)
        if case.split == 'test_part' and case.part not in category.held_out_parts:
            raise ValueError('test_part must ask a held-out part type: '+case.case_id)
        if case.split == 'test_category' and not category.held_out:
            raise ValueError('test_category must use a held-out category: '+case.case_id)
    owner = {}
    for case in cases:
        if owner.setdefault(case.instruction_en, case.part) != case.part:
            raise ValueError('One instruction refers to two part types: '+case.instruction_en)
    for control in controls:
        if control.split != 'control' or control.expected != 'blocked_failure':
            raise ValueError('Controls must be separate expected-failure cases')
        if control.scene.scene_id in by_scene:
            raise ValueError('Control reuses a planned scene id')
        obstacle = control.scene.obstacles[0]
        clearance = keep_out_clearance(control.scene.bar, (control.scene.x_from_base_m, control.scene.y_m),
                                       control.scene.yaw_deg, (obstacle.x_from_base_m, obstacle.y_m),
                                       obstacle.half_size_m)
        if clearance >= 0:
            raise ValueError('Control obstacle is not inside the keep-out zone: '+control.case_id)

    def tally(selected):
        planned = [case for case in selected if case.role == 'planned']
        sectors = {}
        for case in planned:
            key = f'{case.category}/{case.part}'
            sectors.setdefault(key, [0, 0, 0, 0])[sector(case.scene, case.part)] += 1
        return dict(episodes=len(planned), reserve_episodes=sum(case.role == 'reserve' for case in selected),
                    scenes=len({case.scene.scene_id for case in planned}),
                    held_out_phrasing=sum(case.phrasing == 'held_out' for case in planned),
                    obstacles={str(n): sum(len(case.scene.obstacles) == n for case in planned) for n in (0, 1, 2)},
                    corrections_planned=sum(case.correction_planned for case in planned),
                    direction_sectors=sectors)

    by_split = {split: tally([case for case in cases if case.split == split]) for split in SPLITS}
    for key, counts in by_split['train']['direction_sectors'].items():
        if unbalanced(counts):
            raise ValueError(f'Training directions are unbalanced for {key}: {counts}')
    used = {case.category for case in list(cases)+list(controls)}
    return dict(by_split=by_split, scenes=len(scenes), controls=len(controls),
                categories={name: dict(asdict(category)) for name, category in CATEGORIES.items() if name in used})


def audit_separation(cases, test_cases):
    """A development plan shares no scene, object instance or layout with the test plan."""
    def keys(selected):
        scenes = {case.scene.scene_id: case.scene for case in selected}.values()
        return ({scene.scene_id for scene in scenes}, {shape_id(scene) for scene in scenes},
                {layout_id(scene) for scene in scenes})

    for kind, mine, theirs in zip(('scene', 'object instance', 'layout'), keys(cases), keys(test_cases)):
        if mine & theirs:
            raise ValueError(f'A {kind} of the development plan is also in the test plan')


def plan_document(name='a0', seed=LAB_SCENE_SEED, settings=SamplingSettings()):
    cases, controls = plan_cases(name, seed, settings)
    audit = audit_plan(cases, controls)
    if name in LAB_PLANS:
        if name in TEST_PLAN:
            audit_separation(cases, plan_cases(TEST_PLAN[name], seed, settings)[0])
        counts = dict(counts=LAB_PLANS[name], scene_yield=plan_scene_yield(LAB_PLANS[name]), rim_yield=RIM_YIELD,
                      reserve_confidence=RESERVE_CONFIDENCE, reserve_min=RESERVE_MIN,
                      separate_from=TEST_PLAN.get(name), template_avoids=TEMPLATE_AVOIDS)
    else:
        counts = dict(counts=PLAN_COUNTS[name], reserve_share=RESERVE_SHARE, reserve_min=RESERVE_MIN)
    document = dict(schema=PLAN_SCHEMA, plan=name, seed=seed, settings=asdict(settings), **counts,
                    templates=TEMPLATES, part_names={part: dict(seen=list(names[0]), held_out=list(names[1]))
                                                     for part, names in plan_part_names(
                                                         case.category for case in cases).items()},
                    held_out_part_types=list(HELD_OUT_PART_TYPES), audit=audit,
                    cases=[case.describe() for case in cases], controls=[case.describe() for case in controls])
    document['plan_sha256'] = canonical_digest(document)
    return document, cases, controls
