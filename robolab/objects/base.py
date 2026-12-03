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

    def volume(self):
        """Volume in m^3 (as MuJoCo computes a geom's mass from its density)."""
        size = self.size
        if self.kind == 'box':
            return 8*size[0]*size[1]*size[2]
        if self.kind == 'sphere':
            return 4/3*math.pi*size[0]**3
        if self.kind == 'ellipsoid':
            return 4/3*math.pi*size[0]*size[1]*size[2]
        if self.kind == 'cylinder':
            return math.pi*size[0]**2*2*size[1]
        if self.kind == 'capsule':
            return math.pi*size[0]**2*2*size[1]+4/3*math.pi*size[0]**3
        raise ValueError(f'unknown geom kind {self.kind!r}')


# The Panda fingers, measured on the model with the gripper open and pointing down (A2): the pads reach from
# PAD_BELOW_SITE_M below the grip site to PAD_ABOVE_SITE_M above it, the fingertips FINGERTIP_BELOW_SITE_M below.
# Across the closing axis the pads are 2 x PAD_HALF_WIDTH_M wide and the fingers 2 x FINGER_HALF_WIDTH_M (A3b).
# Above the pads a finger's collision hull reaches 44.5 mm above the site, its inner face 0.4 mm behind the pad's
# at the pad and 3 mm behind it at the top: a part wider than the one the pads hold, just above it, meets the
# fingers before the pads close.
PAD_BELOW_SITE_M = .0044
PAD_ABOVE_SITE_M = .0116
FINGERTIP_BELOW_SITE_M = .0130
PAD_CENTRE_ABOVE_SITE_M = (PAD_ABOVE_SITE_M-PAD_BELOW_SITE_M)/2
PAD_HALF_WIDTH_M = .008
FINGER_HALF_WIDTH_M = .0105
# The hand (A4b): between the fingers, within 73 mm of the grip site along the closing axis and 31.6 mm across it,
# its lowest point is HAND_ABOVE_SITE_M above the site; its two end pieces, beyond 73 mm, reach down to 31 mm.
# Whatever stands between the fingers must stay HAND_GAP_M below the hand: twice the teacher's 5 mm clearance
# between the arm and the target (its checker rejects a gap of exactly 5 mm), which also covers the gripper
# dropping a few millimetres near the robot (A3b).
HAND_ABOVE_SITE_M = .0908
HAND_GAP_M = .010

# Grasp options keep these margins (the teacher's checker wants 2 mm between the fingers and the table).
TABLE_GAP_M = .004               # fingertips stay this high above the table
PAD_MARGIN_M = .001              # pads stay this far inside the band of the part they hold
LOWEST_SITE_M = FINGERTIP_BELOW_SITE_M+TABLE_GAP_M
PREFERENCE_STEP = .05            # score added per step away from the first listed option


def horizontal(degrees):
    """Unit horizontal direction `degrees` from +x (rounded, so 90 degrees is exactly +y)."""
    return (round(math.cos(math.radians(degrees)), 12), round(math.sin(math.radians(degrees)), 12), 0.)


def tip_pitch(com_x, pivot_x, far_x, far_gap):
    """Pitch (radians, far end down) of an object lying on a face that ends at x = pivot_x and whose far end, at
    x = far_x, is far_gap above the table when level: it tips onto the far end only if its centre of mass is
    beyond the face."""
    if com_x <= pivot_x or far_gap <= 0:
        return 0.
    return math.atan2(far_gap, far_x-pivot_x)


def lowest_tipped_site(x, pivot_x, pitch):
    """The lowest object-frame grip-site height at x that is still LOWEST_SITE_M above the table once the object
    has tipped by `pitch` about the table line at pivot_x."""
    return (LOWEST_SITE_M+(x-pivot_x)*math.sin(pitch))/math.cos(pitch)


def site_band(low, high):
    """Grip-site heights (lowest, highest) that keep both pads PAD_MARGIN_M inside the band [low, high] of a part;
    none if highest < lowest."""
    return low+PAD_BELOW_SITE_M+PAD_MARGIN_M, high-PAD_ABOVE_SITE_M-PAD_MARGIN_M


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

    def centre_of_mass(self):
        """Centre of mass in the object frame, from the geoms' volumes and their parts' densities (overlapping
        geoms count twice, as in MuJoCo)."""
        masses = np.array([geom.volume()*self.part_density(geom.part) for geom in self.geoms()])
        positions = np.array([geom.pos for geom in self.geoms()], float)
        return masses @ positions/masses.sum()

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
