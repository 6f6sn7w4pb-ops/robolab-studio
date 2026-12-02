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
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math

from .grasp_teacher import correction_settings
from .lab_sampling import LAB_SCENE_SEED, SamplingSettings, keep_out_clearance, sample_lab_scene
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
HELD_OUT_PART_TYPES = ('rim',)          # design 3.5: never asked in training or validation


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
}

# Scenes per (category, family, split) for the named plans. 'a0' exercises the whole pipeline with the
# stepped bar only; the 2,000-episode plan follows once phase A adds the other categories.
PLAN_COUNTS = {
    'a0': {'train': 30, 'validation': 4, 'test_instance': 10},
    'smoke': {'train': 2, 'validation': 1, 'test_instance': 2},     # a few minutes, for pipeline checks
}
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
    return canonical_digest([scene.family, asdict(scene.bar)])


def layout_id(scene):
    return canonical_digest([scene.x_from_base_m, scene.y_m, scene.yaw_deg,
                             [asdict(obstacle) for obstacle in scene.obstacles]])


def part_heading_deg(scene, part):
    """Direction of a stepped-bar part from the bar's origin, world degrees (thick end at the local -x)."""
    return (scene.yaw_deg+(180. if part == 'thick' else 0.)) % 360.


def sector(scene, part):
    return int(part_heading_deg(scene, part)//90)


def case_id(key, part):
    return f"{key.replace('/', '-')}_{part}"


def _names(part, phrasing):
    seen, held_out = PART_NAMES[part]
    return held_out if phrasing == 'held_out' and held_out else seen


def scene_cases(seed, category, scene, parts, phrasing, role):
    """One case per part, sharing the template and the name style (only the part word differs)."""
    pool = TEMPLATES[phrasing]
    template = pool[min(int(uniform(seed, scene.scene_id, 'template', 0, len(pool))), len(pool)-1)]
    style = uniform(seed, scene.scene_id, 'name_style', 0, 1)
    cases = []
    for part in parts:
        names = _names(part, phrasing)
        name = names[min(int(style*len(names)), len(names)-1)]
        identifier = case_id(scene.scene_id, part)
        cases.append(LabCase(identifier, scene, category.name, part,
                             template.format(object=category.noun, part=name), phrasing, template, name, role,
                             correction_planned=correction_settings(identifier) is not None))
    return cases


def _paired_parts(category, split, index):
    if split == 'test_part':
        return category.held_out_parts[:1]
    askable = category.askable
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


def plan_cases(name='a0', seed=LAB_SCENE_SEED, settings=SamplingSettings(), counts=None):
    """Cases (planned and reserve) and controls of a named plan."""
    counts = counts or PLAN_COUNTS[name]
    cases = []
    for category in CATEGORIES.values():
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

    held_out_names = {name for seen, held in PART_NAMES.values() for name in held}
    held_out_templates = set(TEMPLATES['held_out'])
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
        if sum(counts) >= BALANCE_MIN_EPISODES and min(counts) < .1*sum(counts):
            raise ValueError(f'Training directions are unbalanced for {key}: {counts}')
    return dict(by_split=by_split, scenes=len(scenes), controls=len(controls),
                categories={name: dict(asdict(category)) for name, category in CATEGORIES.items()})


def plan_document(name='a0', seed=LAB_SCENE_SEED, settings=SamplingSettings()):
    cases, controls = plan_cases(name, seed, settings)
    audit = audit_plan(cases, controls)
    document = dict(schema=PLAN_SCHEMA, plan=name, seed=seed, settings=asdict(settings),
                    counts=PLAN_COUNTS[name], reserve_share=RESERVE_SHARE, reserve_min=RESERVE_MIN, templates=TEMPLATES,
                    part_names={part: dict(seen=list(names[0]), held_out=list(names[1]))
                                for part, names in PART_NAMES.items()},
                    held_out_part_types=list(HELD_OUT_PART_TYPES), audit=audit,
                    cases=[case.describe() for case in cases], controls=[case.describe() for case in controls])
    document['plan_sha256'] = canonical_digest(document)
    return document, cases, controls
