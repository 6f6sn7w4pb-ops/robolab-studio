"""Shapes several categories share, built from boxes: octagonal prisms, round walls and rings of feet.

A lying round part is an octagonal prism (a shell of eight face boxes) so it rests on a face and cannot roll
(design 3.2); a standing round object stands on a ring of small boxes, never on a cylinder face (MuJoCo gives a
cylinder face on a flat surface one contact point, and the rim experiment's cup slid on it).
"""
import math

from .base import GeomSpec, yaw_quat


def _roll_quat(degrees):
    """Rotation about the object's x axis."""
    half = math.radians(degrees)/2
    return (math.cos(half), math.sin(half), 0., 0.)


def octagon_prism(prefix, part, x0, x1, across, wall, axis_z, axis_y=0.):
    """A shell of eight face boxes around a prism along x from x0 to x1, `across` the outer flats, one face
    down (it rests on that face). The faces' outer surfaces lie `across`/2 from the axis."""
    length = x1-x0
    side = across*math.tan(math.pi/8)                  # outer side length of the regular octagon
    middle = across/2-wall/2
    geoms = []
    for k in range(8):
        angle = -90.+45.*k                              # face normal in the y-z plane; k = 0 points down
        normal_y, normal_z = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        geoms.append(GeomSpec(f'{prefix}_{k}', 'box', (length/2, side/2, wall/2),
                              ((x0+x1)/2, axis_y+middle*normal_y, axis_z+middle*normal_z), part, _roll_quat(angle-90.)))
    return geoms


def octagon_plug(prefix, part, x0, x1, across, axis_z, axis_y=0.):
    """A cylinder inside the octagon (radius just under the flats) closing a prism's end, along x."""
    return GeomSpec(prefix, 'cylinder', (across/2-.0005, (x1-x0)/2), ((x0+x1)/2, axis_y, axis_z), part,
                    (math.cos(math.pi/4), 0., math.sin(math.pi/4), 0.))


def wall_ring(prefix, part, radius, z0, z1, wall, segments):
    """A round wall of boxes whose outer faces meet at the polygon's corners (like a cup's wall)."""
    half_width = radius*math.tan(math.pi/segments)
    middle = radius-wall/2
    geoms = []
    for k in range(segments):
        angle = 360.*k/segments
        geoms.append(GeomSpec(f'{prefix}_{k:02d}', 'box', (wall/2, half_width, (z1-z0)/2),
                              (middle*math.cos(math.radians(angle)), middle*math.sin(math.radians(angle)), (z0+z1)/2),
                              part, yaw_quat(angle)))
    return geoms


def feet_ring(prefix, part, radius, count=12, height=.003, depth=.004):
    """Small boxes standing on the table under the rim of a solid round object."""
    middle = radius-depth/2
    half_width = .6*middle*math.tan(math.pi/count)
    return [GeomSpec(f'{prefix}_{k:02d}', 'box', (depth/2, half_width, height/2),
                     (middle*math.cos(2*math.pi*k/count), middle*math.sin(2*math.pi*k/count), height/2), part,
                     yaw_quat(360.*k/count)) for k in range(count)]
