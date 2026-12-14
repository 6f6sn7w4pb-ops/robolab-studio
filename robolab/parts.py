"""Part tables: which collision geoms of a target object make up each named part.

An instruction asks for a part *type* from the shared vocabulary (``handle``, ``rim``, ...). A
target object carries a ``PartTable``; each entry has a name that is unique within the object and
is what verdicts and traces record, the type it answers to, and its collision geoms. An object can
have several parts of one type (the two ends of a dumbbell); grasping any one of them answers the
instruction, but both pads must be on the same part.

The two-part stepped bar of the first datasets is the special case whose part names equal their
types (``thick`` and ``thin``), so every file recorded before part tables existed reads unchanged.
See docs/DATA_GENERATOR_DESIGN.md sections 3.1 and 3.3.
"""
from dataclasses import dataclass
import re


# Part-type vocabulary: type -> (default English name used in instructions, Chinese display label).
PART_TYPES = {
    'thick': ('thick end', '粗端'),
    'thin': ('thin end', '细端'),
    'handle': ('handle', '把手'),
    'body': ('body', '主体'),
    'head': ('head', '头部'),
    'cap': ('cap', '盖子'),
    'neck': ('neck', '颈部'),
    'rim': ('rim', '口沿'),
    # Phase C (DATA_GENERATOR_DESIGN_BC.md): parts named by geometry
    'long_arm': ('long arm', '长臂'),
    'short_arm': ('short arm', '短臂'),
    'knob': ('knob', '旋钮'),
    'base': ('base', '底座'),
    'round_peg': ('round peg', '圆销'),
    'square_peg': ('square peg', '方销'),
    'top_tier': ('top tier', '顶层'),
    'middle_tier': ('middle tier', '中层'),
    'bottom_tier': ('bottom tier', '底层'),
    'ball': ('ball', '球'),
    'round_post': ('round post', '圆柱'),
    'square_post': ('square post', '方柱'),
    'cube': ('cube', '方块'),
    'side_arm': ('side arm', '侧臂'),
    'rounded_end': ('rounded end', '圆端'),
    'square_end': ('square end', '方端'),
    'low_step': ('low step', '低台阶'),
    'high_step': ('high step', '高台阶'),
    'tall_post': ('tall post', '高柱'),
    'short_post': ('short post', '矮柱'),
    # Geoms that belong to no askable part (a mug's bottom disk). Never asked for.
    'other': ('other', '其他部分'),
}
UNASKABLE_TYPES = frozenset({'other'})


def valid_part_name(name):
    """Part names and types are short lowercase identifiers (thick, handle_0)."""
    return isinstance(name, str) and re.fullmatch(r'[a-z][a-z0-9_]{0,63}', name) is not None


def part_label_zh(name):
    """Chinese display label of a part name that is a vocabulary type; other names are shown as they are."""
    return PART_TYPES[name][1] if name in PART_TYPES else name


@dataclass(frozen=True)
class Part:
    name: str                  # unique within the object; recorded in verdicts and traces
    part_type: str             # vocabulary key an instruction asks for
    geoms: tuple               # collision geom names
    part_id: int               # 0-based index in the table
    graspable: bool = True     # may be the requested part


@dataclass(frozen=True)
class PartTable:
    body: str
    parts: tuple

    def __post_init__(self):
        if not self.parts:
            raise ValueError('a part table needs at least one part')
        names = [part.name for part in self.parts]
        geoms = [geom for part in self.parts for geom in part.geoms]
        if len(set(names)) != len(names):
            raise ValueError('part names must be unique within an object')
        if not all(valid_part_name(name) for name in names):
            raise ValueError('part names must be short lowercase identifiers')
        if [part.part_id for part in self.parts] != list(range(len(self.parts))):
            raise ValueError('part ids must be 0..n-1 in table order')
        if not all(part.geoms for part in self.parts) or len(set(geoms)) != len(geoms):
            raise ValueError('every part needs geoms and no geom may belong to two parts')
        for part in self.parts:
            if part.part_type not in PART_TYPES:
                raise ValueError(f'unknown part type {part.part_type!r}')
            if part.graspable and part.part_type in UNASKABLE_TYPES:
                raise ValueError(f'part type {part.part_type!r} cannot be graspable')
        object.__setattr__(self, '_by_name', {part.name: part for part in self.parts})
        object.__setattr__(self, '_by_geom', {geom: part.name for part in self.parts for geom in part.geoms})

    @property
    def names(self):
        return tuple(part.name for part in self.parts)

    @property
    def part_by_geom(self):
        """geom name -> part name, in table order."""
        return dict(self._by_geom)

    def part(self, name):
        return self._by_name[name]

    def type_of(self, name):
        return self._by_name[name].part_type

    def part_of_geom(self, geom):
        try:
            return self._by_geom[geom]
        except KeyError:
            raise ValueError(f'target geom {geom!r} is not in the part table of {self.body}') from None

    def askable_types(self):
        """Part types an instruction may ask for, in table order."""
        return tuple(dict.fromkeys(part.part_type for part in self.parts if part.graspable))

    def check_requested(self, part_type):
        if part_type not in self.askable_types():
            raise ValueError(f'{self.body} has no graspable part of type {part_type!r}')
        return part_type

    def answers(self, name, part_type):
        """True when grasping the part `name` answers a request for `part_type`."""
        return self.type_of(name) == part_type

    def other_names(self, part_type):
        """Names of every part that does not answer `part_type` (graspable or not)."""
        return tuple(part.name for part in self.parts if part.part_type != part_type)

    def aim_for(self, part_type):
        """The part a center-aiming teacher grasps for `part_type`: the first graspable one."""
        return next(part.name for part in self.parts if part.graspable and part.part_type == self.check_requested(part_type))

    def wrong_aim_for(self, part_type):
        """The part a wrong-part control grasps: the first graspable part of another type."""
        self.check_requested(part_type)
        for part in self.parts:
            if part.graspable and part.part_type != part_type:
                return part.name
        raise ValueError(f'{self.body} has no graspable part other than {part_type!r}')

    def center_world(self, model, data, name):
        """World position of a part: its geom center, or the mean of its geom centers.

        The mean is only a reference point; for a ring-shaped part (a rim) it lies on the ring's axis.
        """
        ids = [model.geom(geom).id for geom in self._by_name[name].geoms]
        if len(ids) == 1:
            return data.geom_xpos[ids[0]].copy()
        return data.geom_xpos[ids].mean(axis=0)

    def check_model(self, model):
        """Every geom of the target body must belong to exactly one part, and every table geom must exist."""
        body = model.body(self.body).id
        in_model = {model.geom(i).name for i in range(model.ngeom) if model.geom_bodyid[i] == body}
        missing = sorted(set(self._by_geom)-in_model)
        unlabelled = sorted(in_model-set(self._by_geom))
        if missing or unlabelled:
            raise ValueError(f'part table of {self.body} does not match the model: '
                             f'missing {missing}, unlabelled {unlabelled}')

    def describe(self):
        """JSON-ready description for manifests and results."""
        return dict(body=self.body, parts=[dict(name=part.name, part_type=part.part_type, geoms=list(part.geoms),
                                                part_id=part.part_id, graspable=part.graspable)
                                           for part in self.parts])

    @classmethod
    def from_description(cls, description):
        return cls(description['body'], tuple(Part(item['name'], item['part_type'], tuple(item['geoms']),
                                                   item['part_id'], item['graspable'])
                                              for item in description['parts']))


def single_geom_parts(body, entries):
    """Table where each part is one geom named f'{body}_{name}'. entries: (name, part_type[, graspable])."""
    return PartTable(body, tuple(Part(name, part_type, (f'{body}_{name}',), index, *rest)
                                 for index, (name, part_type, *rest) in enumerate(entries)))
