"""Measured lab layout: robot table, object table and RealSense D455 cameras around the Panda.

The P4 scenes put the Panda and the objects on one floor plane. In the lab the Panda stands on
its own table and the objects lie on a lower table in front of it. ``lab_xml_hook`` rewrites a
P4 scene (PilotScene.install's xml_hook) into that layout; robot, controller and objects are
unchanged, only their heights and the surrounding furniture and cameras differ.

World frame: the scene's own (x forward from the robot, z up, metres). The robot base keeps its
x/y; the floor stays at z = 0. All lengths are metres.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .p4_parts import TARGET, SteppedBar
from .p4_pilot_scene import OBSTACLE

ROBOT_BASE = 'robot0_base'
HAND_BODY = 'robot0_right_hand'
OBSTACLE_BODY = 'milk_1_main'

# RealSense D455 colour sensor (OV9782, global shutter): nominal retail values (90 x 65 deg at
# 1280 x 800; some listings say 86 x 57 deg). The 2026-11-17 camera study
# (scripts/study_lab_cameras.py) ran with these; the measured units are D455_UNITS below.
D455_RGB = dict(width=1280, height=800, vfov_deg=65., hfov_deg=90., alt_vfov_deg=57.,
                body_m=(.124, .029, .026))      # length, height, depth

# The lab's two D455 units, read from the cameras on 2026-11-25 (docs/D455_CAMERA_PARAMS.md,
# docs/calibration/d455_cameras.json; roles assigned by the user the same day). fovy is MuJoCo's
# vertical field of view of the 1280 x 800 colour stream, 2 atan(800 / (2 fy)). The two units'
# focal lengths differ by 2.4 %, so each simulated camera uses its own unit's value.
D455_UNITS = {
    'wrist': dict(label='camera1', serial='246322302827', fovy_deg=63.7889),
    'external': dict(label='camera2', serial='141322252821', fovy_deg=65.0309),
}

# The RGB lens is not at the middle of the 124 mm body. The cameras' own extrinsics put it
# 58.9 mm from the left infrared imager towards the right one, and the imagers 95.0 mm apart;
# with the imagers symmetric about the body centre (an assumption, to be checked with
# calipers), the lens sits 11.4 mm from the centre towards the image's right.
D455_LENS_FROM_CENTRE_M = .0114


@dataclass(frozen=True)
class LabLayout:
    """Measurements from the lab (user, 2026-11-17). Object table abuts the robot table's front
    long edge, centred on the robot. The robot table width (0.60) was not measured."""
    robot_table_height: float = .89
    robot_table_length: float = 1.20       # along y
    robot_table_width: float = .60         # along x
    base_to_front_edge: float = .21        # robot base centre to the long edge it faces
    base_to_short_edge: float = .60        # robot base centre to one short edge
    object_table_height: float = .74
    object_table_length: float = 1.00      # along y
    object_table_width: float = .60        # along x
    gap: float = 0.                        # between the two tables
    table_rgba: tuple = (.93, .91, .86, 1.)   # white with a slight beige tint
    top_thickness: float = .03
    leg_size: float = .04

    def front_edge_x(self, base_x):
        return base_x+self.base_to_front_edge

    def object_table_x(self, base_x):
        near = self.front_edge_x(base_x)+self.gap
        return near, near+self.object_table_width

    def workspace_center(self, base_x):
        near, far = self.object_table_x(base_x)
        return np.array([(near+far)/2, 0., self.object_table_height])


def camera_axes(position, target, up=(0., 0., 1.)):
    """MuJoCo camera xyaxes (x right, y up, looking along -z) aimed from position at target."""
    forward = np.asarray(target, float)-np.asarray(position, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(forward, (1., 0., 0.))
    right /= np.linalg.norm(right)
    upward = np.cross(right, forward)
    return np.r_[right, upward]


def _fmt(values):
    return ' '.join(f'{float(v):.6g}' for v in values)


def _table(world, name, x0, x1, y0, y1, height, layout, collide):
    rgba = _fmt(layout.table_rgba)
    top = layout.top_thickness
    ET.SubElement(world, 'geom', name=f'{name}_top', type='box', group='1', rgba=rgba,
                  pos=_fmt(((x0+x1)/2, (y0+y1)/2, height-top/2)),
                  size=_fmt(((x1-x0)/2, (y1-y0)/2, top/2)),
                  **({} if collide else dict(contype='0', conaffinity='0')))
    leg = layout.leg_size/2
    for i, (x, y) in enumerate(((x0+leg, y0+leg), (x0+leg, y1-leg), (x1-leg, y0+leg), (x1-leg, y1-leg))):
        ET.SubElement(world, 'geom', name=f'{name}_leg{i}', type='box', group='1', rgba=rgba,
                      contype='0', conaffinity='0', pos=_fmt((x, y, (height-top)/2)),
                      size=_fmt((leg, leg, (height-top)/2)))


def wrist_camera_pose(offset=.06, height=0., tilt_deg=20., aim_depth=.097):
    """Pose in the hand frame of a D455 beside the Franka hand.

    Hand frame (robosuite): +z towards the fingertips, fingers open along y, the camera sits on
    the +x side. ``tilt_deg`` turns the optical axis from +z towards the hand axis; 0 looks
    straight along the fingers. ``aim_depth`` is only reported: the tilt that centres the
    grasp point is atan(offset / (aim_depth - height)).
    """
    tilt = math.radians(tilt_deg)
    forward = np.array([-math.sin(tilt), 0., math.cos(tilt)])     # towards the axis and fingers
    right = np.array([0., 1., 0.])                               # along the finger opening
    up = np.cross(right, forward)
    return np.array([offset, 0., height]), np.r_[right, up], forward, math.degrees(math.atan2(offset, aim_depth-height))


def d455_body_box(position, xyaxes, forward, lens_from_centre=D455_LENS_FROM_CENTRE_M, front_ahead_m=-.001):
    """The D455 body as a box around its RGB lens: (centre, axes, half_sizes), in the frame of
    ``position``. axes rows are the box's length (image right), height (image up) and depth
    (backwards from the lens) directions. ``front_ahead_m`` is how far the front face is ahead of
    the lens: the default keeps it 1 mm behind, so the rendered camera does not see its own body;
    clearance checks use the physical front glass a few millimetres ahead of the optical centre."""
    length, height, depth = D455_RGB['body_m']
    right, up = np.asarray(xyaxes[:3], float), np.asarray(xyaxes[3:], float)
    forward = np.asarray(forward, float)
    centre = np.asarray(position, float)+forward*(front_ahead_m-depth/2)-right*lens_from_centre
    return centre, np.stack([right, up, -forward]), np.array([length/2, height/2, depth/2])


def lab_xml_hook(layout=LabLayout(), cameras=(), wrist=None, d455_body=True, external_fovy_deg=None,
                 wrist_fovy_deg=None):
    """xml_hook for PilotScene.install. cameras: [(name, position, target)] in world metres, all
    rendered as the external unit; wrist: dict(name=..., offset=..., height=..., tilt_deg=...) or
    None. Each D455 unit gets its own measured fovy (D455_UNITS) unless overridden."""
    fovy = D455_UNITS['external']['fovy_deg'] if external_fovy_deg is None else external_fovy_deg
    wrist_fovy = D455_UNITS['wrist']['fovy_deg'] if wrist_fovy_deg is None else wrist_fovy_deg

    def hook(scene, xml_text):
        root = ET.fromstring(xml_text)
        world = root.find('worldbody')
        bodies = {body.get('name'): body for body in root.iter('body')}
        base = bodies[ROBOT_BASE]
        bx, by, _ = map(float, base.get('pos').split())
        base.set('pos', _fmt((bx, by, layout.robot_table_height)))
        for name in (TARGET, OBSTACLE_BODY):
            x, y, z = map(float, bodies[name].get('pos').split())
            bodies[name].set('pos', _fmt((x, y, z+layout.object_table_height)))
        front = layout.front_edge_x(bx)
        y_shift = layout.base_to_short_edge-layout.robot_table_length/2
        _table(world, 'lab_robot_table', front-layout.robot_table_width, front,
               by-layout.robot_table_length/2-y_shift, by+layout.robot_table_length/2-y_shift,
               layout.robot_table_height, layout, collide=True)
        near, far = layout.object_table_x(bx)
        _table(world, 'lab_object_table', near, far, by-layout.object_table_length/2, by+layout.object_table_length/2,
               layout.object_table_height, layout, collide=True)
        for name, position, target in cameras:
            ET.SubElement(world, 'camera', name=name, mode='fixed', pos=_fmt(position),
                          xyaxes=_fmt(camera_axes(position, target)), fovy=f'{fovy:.6g}')
        if wrist:
            hand = bodies[HAND_BODY]
            position, xyaxes, forward, _ = wrist_camera_pose(wrist.get('offset', .06), wrist.get('height', 0.),
                                                             wrist['tilt_deg'])
            if d455_body:
                centre, _, half = d455_body_box(position, xyaxes, forward)
                ET.SubElement(hand, 'geom', name=wrist['name']+'_body', type='box', group='1',
                              contype='0', conaffinity='0', rgba='.12 .12 .13 1', pos=_fmt(centre),
                              xyaxes=_fmt(xyaxes), size=_fmt(half))
            ET.SubElement(hand, 'camera', name=wrist['name'], mode='fixed', pos=_fmt(position),
                          xyaxes=_fmt(xyaxes), fovy=f'{wrist_fovy:.6g}')
        return ET.tostring(root, encoding='unicode')

    return hook


# ---------------------------------------------------------------------------------------------------
# Lab scenes for the new data generator (docs/DATA_GENERATOR_DESIGN.md section 2; phase A0-2).
#
# A LabScene installs the whole lab layout in one rebuild: the Panda on its table, the target and
# 0-2 box obstacles on the object table, and the scene's two policy cameras moved to the lab's D455
# poses (the external unit takes the old agent-view camera's name, the wrist unit the eye-in-hand
# camera's), so every consumer of those names keeps working. Images are rendered 16:10 and padded to
# 224 x 224 like the real D455 -> openpi client path (robolab.images). The arm starts from the old
# datasets' initial pose moved by a small end-effector offset solved with inverse kinematics.

LAB_BASE_XY = (-.6, 0.)                 # the Panda base in the P4 scene; checked at install
EXTERNAL_CAMERA = dict(beyond_far_edge_m=.30, height_m=1.30)   # LAB_CAMERA_STUDY.md: facing the robot
WRIST_MOUNT = dict(offset=.065, height=.010, tilt_deg=36.8)    # WRIST_MOUNT_SPEC.md (o65_h10)
EXTERNAL_CAMERA_NAME = 'agentview'      # the lab's second D455 (camera2)
WRIST_CAMERA_NAME = 'robot0_eye_in_hand'    # the lab's first D455 (camera1), on the hand
OBJECT_TABLE_BODY = 'lab_object_table'
OBJECT_TABLE_TOP = OBJECT_TABLE_BODY+'_top'          # the visible table top (does not collide)
OBJECT_TABLE_SURFACE = OBJECT_TABLE_BODY+'_surface'  # the colliding plane at the top's height
OBSTACLE_PREFIX = 'p4_obstacle_'
OBSTACLE_STYLE = dict(density='420', rgba='.25 .51 .68 1', friction='.9 .02 .001')   # as the P4 obstacle
DROP_CLEARANCE_M = .001                 # bodies start this far above the table top
IK_TOLERANCE_M = 1e-7
IK_TOLERANCE_RAD = 1e-6


@dataclass(frozen=True)
class LabObstacle:
    """A box standing on the object table; position relative to the robot base, metres and degrees."""
    x_from_base_m: float
    y_m: float
    yaw_deg: float
    half_size_m: tuple


@dataclass(frozen=True)
class CameraJitter:
    """Mounting errors of the two D455 units (design decision 8; zero = nominal). Offsets are along the
    camera's own right, up and backward axes; rotations are about the same axes, in degrees."""
    external_offset_m: tuple = (0., 0., 0.)
    external_rotation_deg: tuple = (0., 0., 0.)
    wrist_offset_m: tuple = (0., 0., 0.)
    wrist_rotation_deg: tuple = (0., 0., 0.)


def _axis_rotation(axis, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    x, y, z = axis
    return np.array([[c+x*x*(1-c), x*y*(1-c)-z*s, x*z*(1-c)+y*s],
                     [y*x*(1-c)+z*s, c+y*y*(1-c), y*z*(1-c)-x*s],
                     [z*x*(1-c)-y*s, z*y*(1-c)+x*s, c+z*z*(1-c)]])


def jitter_camera(position, xyaxes, forward, offset_m=(0., 0., 0.), rotation_deg=(0., 0., 0.)):
    """Move a camera by an offset in its own axes and rotate it about its right, up and backward axes."""
    if not any(offset_m) and not any(rotation_deg):
        return np.asarray(position, float), np.asarray(xyaxes, float), np.asarray(forward, float)
    right, up = np.asarray(xyaxes[:3], float), np.asarray(xyaxes[3:], float)
    frame = np.stack([right, up, -np.asarray(forward, float)], axis=1)       # columns: right, up, back
    local = np.eye(3)
    for axis, degrees in zip(np.eye(3), rotation_deg):
        local = local @ _axis_rotation(axis, degrees)
    turned = frame @ local
    moved = np.asarray(position, float)+frame @ np.asarray(offset_m, float)
    return moved, np.r_[turned[:, 0], turned[:, 1]], -turned[:, 2]


def external_camera_pose(layout=LabLayout(), base_xy=LAB_BASE_XY, jitter=CameraJitter()):
    """World pose of the external D455: beyond the object table's far edge, aimed at the table centre."""
    _, far = layout.object_table_x(base_xy[0])
    position = np.array([far+EXTERNAL_CAMERA['beyond_far_edge_m'], base_xy[1], EXTERNAL_CAMERA['height_m']])
    target = layout.workspace_center(base_xy[0])+[0., base_xy[1], 0.]
    forward = (target-position)/np.linalg.norm(target-position)
    return jitter_camera(position, camera_axes(position, target), forward,
                         jitter.external_offset_m, jitter.external_rotation_deg)


def wrist_camera_pose_in_hand(jitter=CameraJitter()):
    """Pose of the wrist D455's RGB lens in the hand frame (WRIST_MOUNT_SPEC.md)."""
    position, xyaxes, forward, _ = wrist_camera_pose(WRIST_MOUNT['offset'], WRIST_MOUNT['height'],
                                                     WRIST_MOUNT['tilt_deg'])
    return jitter_camera(position, xyaxes, forward, jitter.wrist_offset_m, jitter.wrist_rotation_deg)


def world_to_image(points, position, xyaxes, forward, intrinsics):
    """Project world points with a camera pose; returns (uv pixels, depth) in the calibration
    convention (x right, y down, z forward)."""
    right, up = np.asarray(xyaxes[:3], float), np.asarray(xyaxes[3:], float)
    rotation = np.stack([right, -up, np.asarray(forward, float)])            # rows: camera axes
    local = (np.asarray(points, float)-np.asarray(position, float)) @ rotation.T
    uv = (local @ np.asarray(intrinsics, float).T)[:, :2]/local[:, 2:3]
    return uv, local[:, 2]


def solve_pose_ik(model, data, robot, position, rotation, *, iterations=200):
    """Joint angles that put the robot's end-effector site at a world pose (damped least squares,
    joint limits respected). Raises if the pose is not reached within IK_TOLERANCE_*."""
    import mujoco

    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    quat, vector = np.zeros(4), np.zeros(3)
    low, high = robot.limits[:, 0], robot.limits[:, 1]
    for _ in range(iterations):
        mujoco.mj_forward(model, scratch)
        translation = np.asarray(position)-scratch.site_xpos[robot.site]
        mujoco.mju_mat2Quat(quat, (np.asarray(rotation) @ scratch.site_xmat[robot.site].reshape(3, 3).T).ravel())
        if quat[0] < 0:
            quat *= -1
        mujoco.mju_quat2Vel(vector, quat, 1.)
        if np.linalg.norm(translation) <= IK_TOLERANCE_M and np.linalg.norm(vector) <= IK_TOLERANCE_RAD:
            return scratch.qpos[robot.qadr].copy()
        mujoco.mj_jacSite(model, scratch, jp, jr, robot.site)
        jacobian = np.r_[jp[:, robot.vadr], jr[:, robot.vadr]]
        error = np.r_[translation, vector]
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T+1e-6*np.eye(6), error)
        scratch.qpos[robot.qadr] = np.clip(scratch.qpos[robot.qadr]+np.clip(step, -.1, .1), low, high)
    raise ValueError('start pose is not reachable within the IK tolerance')


class _LabSceneParts:
    """What every lab scene shares: obstacles, the target's position and the start pose."""

    @property
    def obstacle_bodies(self):
        return tuple(f'{OBSTACLE_PREFIX}{index}' for index in range(len(self.obstacles)))

    @property
    def obstacle_joints(self):
        return tuple(name+'_joint' for name in self.obstacle_bodies)

    @property
    def obstacle_geoms(self):
        return tuple(name+'_box' for name in self.obstacle_bodies)

    def target_world_xy(self, base_xy=LAB_BASE_XY):
        return base_xy[0]+self.x_from_base_m, base_xy[1]+self.y_m

    @staticmethod
    def _place_camera(camera, position, xyaxes, fovy_deg):
        for key in ('quat', 'axisangle', 'euler', 'zaxis', 'xyaxes'):
            camera.attrib.pop(key, None)
        camera.set('pos', _fmt(position))
        camera.set('xyaxes', _fmt(xyaxes))
        camera.set('fovy', f'{fovy_deg:.6g}')

    def _start_pose(self, engine):
        """Move the end effector by the scene's offset and yaw from the old datasets' start pose."""
        import mujoco

        model, data, robot = engine.model, engine.data, engine.robot
        position = data.site_xpos[robot.site]+np.asarray(self.start_offset_m, float)
        rotation = _axis_rotation((0., 0., 1.), self.start_yaw_deg) @ data.site_xmat[robot.site].reshape(3, 3)
        joints = solve_pose_ik(model, data, robot, position, rotation)
        data.qpos[robot.qadr] = joints
        data.qvel[robot.vadr] = 0.
        mujoco.mj_forward(model, data)
        robot.targets[:] = joints
        robot.servo[:] = joints


HAND_COLLISION_GEOM = 'gripper0_hand_collision'
HAND_MESH = 'gripper0_hand'
HAND_PIECE_SPLIT_M = .075               # from the hand's centre along its long axis; the low ends lie beyond 80 mm


def _stl_vertices(path):
    """Unique vertices of a binary or ASCII STL file (file units)."""
    raw = Path(path).read_bytes()
    count = int(np.frombuffer(raw[80:84], '<u4')[0]) if len(raw) >= 84 else -1
    if len(raw) == 84+50*count:
        triangles = np.frombuffer(raw[84:], np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)),
                                                      ('attribute', '<u2')]))
        points = triangles['vertices'].reshape(-1, 3)
    else:
        points = np.array([line.split()[1:4] for line in raw.decode('ascii').splitlines()
                           if line.strip().startswith('vertex')], float)
    return np.unique(points.astype(float), axis=0)


def split_hand_collision(root):
    """Collide the Panda hand as three boxes (its two ends and its middle) instead of one convex hull.

    The hand's underside is concave: between the fingers it is 91 mm above the grip site, and only its two
    ends (beyond 80 mm along the closing axis) come down to 31 mm. MuJoCo collides a mesh as its convex hull,
    which fills the middle down to 31 mm, and that solid block kept the fingers from reaching around anything
    taller than about 2 cm (a cup's body). Each piece is the bounding box, in the mesh's own frame, of the
    mesh's vertices in that piece, the pieces meeting end to end along the long axis; boxes keep the scene's
    mesh count, which the engine's renderer relies on.
    The original geom keeps its name but no longer collides; the hand's inertia is given explicitly.
    """
    asset = root.find('asset')
    mesh = next(item for item in asset.iter('mesh') if item.get('name') == HAND_MESH)
    if mesh.get('scale') not in (None, '1 1 1'):
        raise ValueError('the hand mesh is scaled; splitting it is not supported')
    vertices = _stl_vertices(mesh.get('file'))
    axis = int(np.argmax(np.ptp(vertices, axis=0)))
    centre = (vertices[:, axis].min()+vertices[:, axis].max())/2
    offset = vertices[:, axis]-centre
    pieces = (('left', offset < -HAND_PIECE_SPLIT_M), ('middle', np.abs(offset) <= HAND_PIECE_SPLIT_M),
              ('right', offset > HAND_PIECE_SPLIT_M))
    body = next(item for item in root.iter('body') if any(geom.get('name') == HAND_COLLISION_GEOM
                                                         for geom in item.findall('geom')))
    original = next(geom for geom in body.findall('geom') if geom.get('name') == HAND_COLLISION_GEOM)
    if original.get('pos') not in (None, '0 0 0'):
        raise ValueError('the hand collision geom is offset; splitting it is not supported')
    quat = [float(v) for v in original.get('quat', '1 0 0 0').split()]
    w, x, y, z = np.asarray(quat)/np.linalg.norm(quat)
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    keep = {key: value for key, value in original.attrib.items() if key not in ('name', 'mesh', 'type', 'quat', 'pos')}
    bounds = {'left': (offset.min(), -HAND_PIECE_SPLIT_M), 'middle': (-HAND_PIECE_SPLIT_M, HAND_PIECE_SPLIT_M),
              'right': (HAND_PIECE_SPLIT_M, offset.max())}
    for name, chosen in pieces:
        low, high = vertices[chosen].min(axis=0), vertices[chosen].max(axis=0)
        low[axis], high[axis] = centre+bounds[name][0], centre+bounds[name][1]     # the pieces meet end to end
        ET.SubElement(body, 'geom', name=f'{HAND_COLLISION_GEOM}_{name}', type='box', pos=_fmt(rotation @ ((low+high)/2)),
                      quat=_fmt(quat), size=_fmt((high-low)/2), **keep)
    original.set('contype', '0')
    original.set('conaffinity', '0')


def install_lab_scene(scene, engine, place_target, xml_hook=None, hand_pieces=False):
    """Robot table and base height, target, obstacles, object table and cameras of a lab scene, then one rebuild.

    The P4 scene must be prepared (SteppedBar.install without a rebuild). `place_target(world, bodies, x, y, top)`
    puts the target body at the world position (x, y) on the table top `top` and returns it.
    """
    from .images import PROFILE_D455
    from .p4_parts import DISTRACTOR
    from .p5_variation import ANTI_ROLL_PAIR

    layout = scene.layout
    root = ET.fromstring(engine.base_xml)
    world = root.find('worldbody')
    bodies = {body.get('name'): body for body in root.iter('body')}
    base = bodies[ROBOT_BASE]
    base_x, base_y, base_z = map(float, base.get('pos').split())
    if (base_x, base_y, base_z) != (LAB_BASE_XY[0], LAB_BASE_XY[1], 0.):
        raise ValueError('lab scenes need the P4 Panda base at the LIBERO position')
    base.set('pos', _fmt((base_x, base_y, layout.robot_table_height)))
    top = layout.object_table_height

    x, y = scene.target_world_xy()
    target = place_target(world, bodies, x, y, top)

    world.remove(bodies[DISTRACTOR])
    for name, obstacle in zip(scene.obstacle_bodies, scene.obstacles):
        half = obstacle.half_size_m
        half_yaw = math.radians(obstacle.yaw_deg)/2
        body = ET.SubElement(world, 'body', name=name, pos=_fmt((base_x+obstacle.x_from_base_m, base_y+obstacle.y_m,
                                                                 top+half[2]+DROP_CLEARANCE_M)),
                             quat=_fmt((math.cos(half_yaw), 0., 0., math.sin(half_yaw))))
        ET.SubElement(body, 'freejoint', name=name+'_joint')
        ET.SubElement(body, 'geom', name=name+'_box', type='box', group='1', size=_fmt(half), **OBSTACLE_STYLE)

    front = layout.front_edge_x(base_x)
    y_shift = layout.base_to_short_edge-layout.robot_table_length/2
    _table(world, 'lab_robot_table', front-layout.robot_table_width, front,
           base_y-layout.robot_table_length/2-y_shift, base_y+layout.robot_table_length/2-y_shift,
           layout.robot_table_height, layout, collide=True)
    near, far = layout.object_table_x(base_x)
    table = ET.SubElement(world, 'body', name=OBJECT_TABLE_BODY)
    _table(table, OBJECT_TABLE_BODY, near, far, base_y-layout.object_table_length/2,
           base_y+layout.object_table_length/2, top, layout, collide=False)
    # The table collides as a plane (a half-space at the top's height, hidden in group 3). Against a
    # box top MuJoCo gives a lying cylinder one contact point and the cylinder bar rocks and rolls;
    # a plane gives the line contact the floor scenes had. Nothing in the workspace reaches below it.
    ET.SubElement(table, 'geom', name=OBJECT_TABLE_SURFACE, type='plane', group='3', rgba='0 0 0 0',
                  pos=_fmt(((near+far)/2, base_y, top)),
                  size=_fmt(((far-near)/2, layout.object_table_length/2, .01)))

    cameras = {camera.get('name'): camera for camera in root.iter('camera')}
    position, xyaxes, _ = external_camera_pose(layout, (base_x, base_y), scene.camera_jitter)
    scene._place_camera(cameras[EXTERNAL_CAMERA_NAME], position, xyaxes, D455_UNITS['external']['fovy_deg'])
    position, xyaxes, forward = wrist_camera_pose_in_hand(scene.camera_jitter)
    scene._place_camera(cameras[WRIST_CAMERA_NAME], position, xyaxes, D455_UNITS['wrist']['fovy_deg'])
    centre, _, half = d455_body_box(position, xyaxes, forward)
    ET.SubElement(bodies[HAND_BODY], 'geom', name='lab_wrist_d455_body', type='box', group='1', contype='0',
                  conaffinity='0', rgba='.12 .12 .13 1', pos=_fmt(centre), xyaxes=_fmt(xyaxes), size=_fmt(half))

    if hand_pieces:
        split_hand_collision(root)

    if scene.rolled:
        contact = root.find('contact')
        if contact is None:
            contact = ET.SubElement(root, 'contact')
        ET.SubElement(contact, 'exclude', body1=target.get('name'), body2=OBJECT_TABLE_BODY)
        for geom in target.findall('geom'):
            ET.SubElement(contact, 'pair', geom1=geom.get('name'), geom2=OBJECT_TABLE_SURFACE, **ANTI_ROLL_PAIR)

    engine.base_xml = ET.tostring(root, encoding='unicode')
    if xml_hook is not None:
        engine.base_xml = xml_hook(scene, engine.base_xml)
    engine._rebuild()
    scene._start_pose(engine)
    engine.image_profile = PROFILE_D455
    engine._set_checkpoint()


@dataclass(frozen=True)
class LabScene(_LabSceneParts):
    """A planned lab scene with the stepped bar. Positions are relative to the robot base (x forward, y left),
    metres."""
    scene_id: str
    family: str
    split: str
    bar: SteppedBar
    x_from_base_m: float
    y_m: float
    yaw_deg: float
    obstacles: tuple = ()
    start_offset_m: tuple = (0., 0., 0.)     # end-effector offset from the nominal start pose (world axes)
    start_yaw_deg: float = 0.                # end-effector turn about the world vertical
    camera_jitter: CameraJitter = CameraJitter()
    anti_roll: bool = True                   # rolling-resistant table contacts for the cylinder family
    held_out_phrasing: bool = False
    layout: LabLayout = LabLayout()

    @property
    def part_table(self):
        from .p4_parts import PART_TABLE
        return PART_TABLE

    @property
    def rolled(self):
        from .p5_variation import ANTI_ROLL_FAMILIES
        return self.anti_roll and self.family in ANTI_ROLL_FAMILIES

    def install(self, engine, xml_hook=None):
        """Build the scene into a freshly loaded P4 engine (engine.load_task first) with one rebuild."""
        from .p4_pilot_scene import shape_family

        self.bar.install(engine, rebuild=False)

        def place(world, bodies, x, y, top):
            target = bodies[TARGET]
            half_yaw = math.radians(self.yaw_deg)/2
            target.set('pos', _fmt((x, y, top+DROP_CLEARANCE_M)))
            target.set('quat', _fmt((math.cos(half_yaw), 0., 0., math.sin(half_yaw))))
            shape_family(target, self.family)
            return target

        install_lab_scene(self, engine, place, xml_hook)


@dataclass(frozen=True)
class LabObjectScene(_LabSceneParts):
    """A planned lab scene with a parametric object (robolab.objects) as the target, in the same layout as
    LabScene. `family` is the category's shape family; `target` the object instance."""
    scene_id: str
    category: str
    family: str
    split: str
    target: object
    x_from_base_m: float
    y_m: float
    yaw_deg: float
    obstacles: tuple = ()
    start_offset_m: tuple = (0., 0., 0.)
    start_yaw_deg: float = 0.
    camera_jitter: CameraJitter = CameraJitter()
    held_out_phrasing: bool = False
    layout: LabLayout = LabLayout()

    rolled = False                           # objects that lie on the table are made not to roll (design 3.2)

    @property
    def part_table(self):
        from .objects import OBJECT_BODY
        return self.target.part_table(OBJECT_BODY)

    def install(self, engine, xml_hook=None):
        """Build the scene into a freshly loaded P4 engine (engine.load_task first) with one rebuild."""
        from .objects import OBJECT_BODY

        SteppedBar().install(engine, rebuild=False)        # prepares the P4 scene; its bar is replaced below

        def place(world, bodies, x, y, top):
            index = list(world).index(bodies[TARGET])
            world.remove(bodies[TARGET])
            half_yaw = math.radians(self.yaw_deg)/2
            body = self.target.build(world, OBJECT_BODY, (x, y, top+DROP_CLEARANCE_M),
                                     (math.cos(half_yaw), 0., 0., math.sin(half_yaw)))
            world.remove(body)
            world.insert(index, body)                       # where the bar was, so the body order is unchanged
            return body

        install_lab_scene(self, engine, place, xml_hook, hand_pieces=True)


def scene_from_description(description):
    """The LabScene or LabObjectScene a manifest or plan describes (dataclasses.asdict of the scene)."""
    values = dict(description)
    if 'target' in values:
        from .objects import object_from_description
        values['target'] = object_from_description(dict(values['target'], category=values['category']))
        values['obstacles'] = tuple(LabObstacle(item['x_from_base_m'], item['y_m'], item['yaw_deg'],
                                                tuple(item['half_size_m'])) for item in values['obstacles'])
        values['start_offset_m'] = tuple(values['start_offset_m'])
        values['camera_jitter'] = CameraJitter(**{key: tuple(value) for key, value in values['camera_jitter'].items()})
        values['layout'] = LabLayout(**{key: tuple(value) if isinstance(value, list) else value
                                        for key, value in values['layout'].items()})
        return LabObjectScene(**values)
    values['bar'] = SteppedBar(**values['bar'])
    values['obstacles'] = tuple(LabObstacle(item['x_from_base_m'], item['y_m'], item['yaw_deg'],
                                            tuple(item['half_size_m'])) for item in values['obstacles'])
    values['start_offset_m'] = tuple(values['start_offset_m'])
    values['camera_jitter'] = CameraJitter(**{key: tuple(value) for key, value in values['camera_jitter'].items()})
    values['layout'] = LabLayout(**{key: tuple(value) if isinstance(value, list) else value
                                    for key, value in values['layout'].items()})
    return LabScene(**values)
