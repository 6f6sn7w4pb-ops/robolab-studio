"""Common parts of the parametric objects: geom specs, seeded draws, part tables and the MJCF body."""
from dataclasses import asdict, dataclass, fields
import hashlib
import math
import xml.etree.ElementTree as ET

import numpy as np

OBJECT_BODY = 'lab_target'            # the target body of every object scene (one target per scene)
OBJECT_SEED = 20261202
FRICTION = '1.0 0.02 0.001'           # as the stepped bar
CATEGORY_CLASSES = {}                 # category name -> class, filled by @register


def register(cls):
    CATEGORY_CLASSES[cls.category] = cls
    return cls


def draw(seed, key, field, low, high):
    """Uniform in [low, high) from (seed, key, field) alone, like the scene sampler."""
    digest = hashlib.sha256(f'{seed}|{key}|{field}'.encode()).digest()
    return low+(high-low)*int.from_bytes(digest[:8], 'big')/2**64


def choose(seed, key, field, options):
    return options[min(int(draw(seed, key, field, 0., len(options))), len(options)-1)]


def fmt(values):
    return ' '.join(f'{float(v):.9g}' for v in values)


def yaw_quat(degrees):
    half = math.radians(degrees)/2
    return (math.cos(half), 0., 0., math.sin(half))


def pitch_quat(radians):
    """Rotation about the object's y axis."""
    return (math.cos(radians/2), 0., math.sin(radians/2), 0.)


def quat_matrix(quat):
    w, x, y, z = quat
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@dataclass(frozen=True)
class GeomSpec:
    """One collision geom in the object frame (origin on the table under the object, z up)."""
    name: str                 # suffix: the MJCF name is <body>_<name>
    kind: str                 # box, cylinder, capsule, ellipsoid or sphere (MuJoCo sizes)
    size: tuple
    pos: tuple
    part: str                 # name of the part it belongs to
    quat: tuple = (1., 0., 0., 0.)

    def half_extents(self):
        """Half extents of the geom's own bounding box."""
        if self.kind == 'box' or self.kind == 'ellipsoid':
            return np.asarray(self.size, float)
        if self.kind == 'sphere':
            return np.full(3, self.size[0])
        if self.kind == 'cylinder':
            return np.array([self.size[0], self.size[0], self.size[1]])
        if self.kind == 'capsule':
            return np.array([self.size[0], self.size[0], self.size[1]+self.size[0]])
        raise ValueError(f'unknown geom kind {self.kind!r}')

    def corners(self):
        """The eight corners of the geom's own bounding box, object frame."""
        half = self.half_extents()
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        return np.asarray(self.pos, float)+(signs*half) @ quat_matrix(self.quat).T

    def aabb(self):
        """Exact axis-aligned bounds (min xyz, max xyz) of the geom in the object frame."""
        rotation, centre = quat_matrix(self.quat), np.asarray(self.pos, float)
        if self.kind == 'box':
            corners = self.corners()
            return corners.min(axis=0), corners.max(axis=0)
        if self.kind == 'sphere':
            half = np.full(3, self.size[0])
        elif self.kind == 'ellipsoid':
            half = np.sqrt(((rotation*np.asarray(self.size, float))**2).sum(axis=1))
        elif self.kind in ('capsule', 'cylinder'):
            axis, radius, length = rotation[:, 2], self.size[0], self.size[1]
            spread = np.full(3, radius) if self.kind == 'capsule' else radius*np.sqrt(np.clip(1-axis**2, 0., 1.))
            half = np.abs(axis)*length+spread
        else:
            raise ValueError(f'unknown geom kind {self.kind!r}')
        return centre-half, centre+half


# The Panda fingers, measured on the model with the gripper open and pointing down (A2): the pads reach from
# PAD_BELOW_SITE_M below the grip site to PAD_ABOVE_SITE_M above it, the fingertips FINGERTIP_BELOW_SITE_M below.
PAD_BELOW_SITE_M = .0044
PAD_ABOVE_SITE_M = .0116
FINGERTIP_BELOW_SITE_M = .0130
PAD_CENTRE_ABOVE_SITE_M = (PAD_ABOVE_SITE_M-PAD_BELOW_SITE_M)/2


@dataclass(frozen=True)
class GraspOption:
    """A two-finger grasp of a part for a vertical approach, in the object frame."""
    part: str
    position: tuple           # grip site
    closing: tuple            # unit, horizontal; the opposite direction is the same grasp
    width_m: float            # across the part along the closing axis
    preference: float = 0.    # added to the teacher's score: lower is preferred
    geom: str = ''            # a geom of the part (suffix), for the plan record


class LabObject:
    """Base of the categories. Subclasses are frozen dataclasses with a class-level `category`, `upright`
    (stands on the table or lies on it), `parts` (name, part type, graspable) and `geoms()`."""
    category = ''
    upright = True
    parts = ()

    def geoms(self):
        raise NotImplementedError

    def grasp_options(self, part):
        """GraspOptions for one part (by name); the generic teacher checks them like its own candidates."""
        raise NotImplementedError

    def describe(self):
        return dict(category=self.category, **asdict(self))

    def part_table(self, body=OBJECT_BODY):
        from ..parts import Part, PartTable

        geoms = self.geoms()
        table = []
        for index, (name, part_type, graspable) in enumerate(self.parts):
            names = tuple(f'{body}_{geom.name}' for geom in geoms if geom.part == name)
            table.append(Part(name, part_type, names, index, graspable))
        if sum(len(part.geoms) for part in table) != len(geoms):
            raise ValueError(f'{self.category}: a geom belongs to no declared part')
        return PartTable(body, tuple(table))

    def bounds(self):
        """(min xyz, max xyz) over all geoms, object frame (exact axis-aligned bounds)."""
        boxes = [geom.aabb() for geom in self.geoms()]
        return np.min([low for low, _ in boxes], axis=0), np.max([high for _, high in boxes], axis=0)

    def rgba(self):
        raise NotImplementedError

    def part_rgba(self, part):
        """Colour of one part (default: the object's colour)."""
        return self.rgba()

    def part_density(self, part):
        """Density of one part in kg/m^3 (default: the object's density)."""
        return self.density

    def build(self, parent, body, pos, quat):
        """The MJCF body (free joint, every geom collides, group 1 like the other scene objects)."""
        element = ET.SubElement(parent, 'body', name=body, pos=fmt(pos), quat=fmt(quat))
        ET.SubElement(element, 'freejoint', name=body+'_joint')
        for geom in self.geoms():
            ET.SubElement(element, 'geom', name=f'{body}_{geom.name}', type=geom.kind, group='1',
                          size=fmt(geom.size), pos=fmt(geom.pos), quat=fmt(geom.quat),
                          density=f'{self.part_density(geom.part):.6g}', rgba=fmt(self.part_rgba(geom.part)),
                          friction=FRICTION)
        return element


def object_from_description(description):
    values = dict(description)
    cls = CATEGORY_CLASSES[values.pop('category')]
    names = {field.name for field in fields(cls)}
    if set(values) != names:
        raise ValueError(f'{cls.category}: description fields {sorted(values)} != {sorted(names)}')
    return cls(**values)
