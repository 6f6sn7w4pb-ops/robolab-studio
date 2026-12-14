"""Parametric everyday objects for the lab datasets (design section 3.4, phase A).

Each category is a frozen dataclass built from MuJoCo primitives (boxes, cylinders, capsules, ellipsoids):
- `sample(key, seed)`: parameters from the category's ranges, reproducible from the key and seed;
- `geoms()`: the collision geoms in the object frame (origin on the table under the object, z up);
- `parts` and `part_table()`: every geom belongs to exactly one part;
- `describe()` and `object_from_description()`: a JSON round trip;
- `build(parent, body, pos, quat)`: the MJCF body with a free joint.
"""
from .base import CATEGORY_CLASSES, OBJECT_BODY, OBJECT_SEED, GeomSpec, LabObject, object_from_description
from .bottle import Bottle
from .cup import Mug, Tumbler
from .dumbbell import Dumbbell
from .flashlight import Flashlight
from .frying_pan import FryingPan
from .hammer import Hammer
from .odd_shapes import (BlockCluster, KnobbedBlock, LBlock, PegBoard, PostBoard, RoundEndBar,   # phase C
                         StepBlock, SteppedTower, TBlock)
from .saucepan import Saucepan
from .spray_can import SprayCan

__all__ = ['CATEGORY_CLASSES', 'OBJECT_BODY', 'OBJECT_SEED', 'Bottle', 'Dumbbell', 'Flashlight', 'FryingPan', 'GeomSpec',
           'Hammer', 'LabObject', 'Mug', 'Saucepan', 'SprayCan', 'Tumbler', 'object_from_description']
