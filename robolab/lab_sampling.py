"""Seeded sampling of lab scenes (docs/DATA_GENERATOR_DESIGN.md sections 2.1-2.4; phase A0-2).

Pure data with NumPy only: nothing here touches MuJoCo. Every number is a SHA-256 uniform of
(seed, scene key, field, attempt) (``p4_dataset.uniform``), so a scene key gives the same scene on any
machine. Rejected draws move to the next attempt index of the same field.

Three of the design decisions (all settled 2026-11-30, section 10) are parameters here: the obstacle count
weights (decision 5), the start perturbation (decision 6) and the cameras' mounting jitter (decision 8: on in
the data, external +-1 cm / +-1 deg, wrist +-3 mm / +-1 deg; main test sets use nominal cameras).
"""
from dataclasses import dataclass
import math

import numpy as np

from .images import RENDER_SIZE, content_box, padded_intrinsics
from .lab_scene import (D455_UNITS, LAB_BASE_XY, CameraJitter, LabLayout, LabObstacle, LabScene,
                        external_camera_pose, world_to_image)
from .p4_dataset import (BAR_MARGIN_M, FINGER_SWEEP_HALF_ACROSS_M, FINGER_SWEEP_HALF_ALONG_M, OBSTACLE_CLEARANCE_M,
                         _bar, uniform)

LAB_SCENE_SEED = 20261130
TARGET_X_FROM_BASE_M = (.30, .70)
TARGET_Y_M = (-.40, .40)
FAR_CORNER_CUT_M = .10                  # no target origin within this distance of the two far corners
TABLE_MARGIN_M = .02                    # footprints stay this far inside the object table's edges
VIEW_MARGIN_PX = 2.                     # projected corners stay this far inside the external picture
OBSTACLE_DISTANCE_M = (.08, .25)        # obstacle centre to target origin
OBSTACLE_HALF_SIZE_M = ((.018, .035), (.016, .030), (.025, .045))
OBSTACLE_GAP_M = .01                    # between the bounding circles of two obstacles
MAX_ATTEMPTS = 400


@dataclass(frozen=True)
class SamplingSettings:
    obstacle_count_weights: tuple = (1/3, 1/3, 1/3)     # decision 5: P(0), P(1), P(2) obstacles
    start_offset_m: float = .02                         # decision 6: +- per world axis
    start_yaw_deg: float = 10.                          # decision 6: +- about the vertical
    camera_jitter: bool = True                          # decision 8: mounting errors in the data
    external_offset_m: float = .01                      # external D455 placed on its stand: +- per camera axis
    external_rotation_deg: float = 1.
    wrist_offset_m: float = .003                        # wrist D455 screwed to the printed mount
    wrist_rotation_deg: float = 1.
    anti_roll: bool = True


def bar_extent(bar, family):
    """(half length along the bar axis, half width across it, height) of the whole bar."""
    half_along = bar.segment_length_m+(.010 if family == 'ellipsoid_step' else 0.)
    height = bar.thick_width_m if family == 'cylinder_step' else bar.thick_height_m
    return half_along, bar.thick_width_m/2, height


def _corners(x, y, yaw_deg, half_x, half_y, height):
    """World corners (8 x 3, z from 0 = table top) of a box footprint turned by yaw."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    points = []
    for z in (0., height):
        for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            points.append((x+c*sx*half_x-s*sy*half_y, y+s*sx*half_x+c*sy*half_y, z))
    return np.array(points)


def keep_out_clearance(bar, target_xy, yaw_deg, obstacle_xy, obstacle_half):
    """Gap from an obstacle's bounding circle to the bar and finger keep-out zones (same zones as the
    first datasets, p4_dataset.obstacle_clearance)."""
    yaw = math.radians(yaw_deg)
    dx, dy = obstacle_xy[0]-target_xy[0], obstacle_xy[1]-target_xy[1]
    along = math.cos(yaw)*dx+math.sin(yaw)*dy
    across = -math.sin(yaw)*dx+math.cos(yaw)*dy
    radius = math.hypot(obstacle_half[0], obstacle_half[1])
    length = bar.segment_length_m
    zones = [(length+BAR_MARGIN_M, bar.thick_width_m/2+BAR_MARGIN_M, 0.)]
    zones += [(FINGER_SWEEP_HALF_ALONG_M, FINGER_SWEEP_HALF_ACROSS_M, side*length/2) for side in (-1, 1)]
    gaps = []
    for half_x, half_y, centre in zones:
        gaps.append(math.hypot(max(abs(along-centre)-half_x, 0.), max(abs(across)-half_y, 0.)))
    return min(gaps)-radius


class _View:
    """The external camera's padded policy image, for 'is it in the picture' checks."""
    def __init__(self, layout, jitter):
        self.pose = external_camera_pose(layout, LAB_BASE_XY, jitter)
        self.k = padded_intrinsics(D455_UNITS['external']['fovy_deg'], *RENDER_SIZE)
        u0, v0, u1, v1 = content_box(*RENDER_SIZE)
        self.box = (u0-.5+VIEW_MARGIN_PX, v0-.5+VIEW_MARGIN_PX, u1-.5-VIEW_MARGIN_PX, v1-.5-VIEW_MARGIN_PX)

    def contains(self, points):
        uv, depth = world_to_image(points, *self.pose, self.k)
        u0, v0, u1, v1 = self.box
        return bool(np.all(depth > 0) and np.all((uv[:, 0] >= u0) & (uv[:, 0] <= u1)
                                                 & (uv[:, 1] >= v0) & (uv[:, 1] <= v1)))


def _on_table(points, layout):
    near, far = layout.object_table_x(LAB_BASE_XY[0])
    half = layout.object_table_length/2
    return bool(np.all((points[:, 0] >= near+TABLE_MARGIN_M) & (points[:, 0] <= far-TABLE_MARGIN_M)
                       & (np.abs(points[:, 1]-LAB_BASE_XY[1]) <= half-TABLE_MARGIN_M)))


def _lift(points, layout):
    lifted = points.copy()
    lifted[:, 2] += layout.object_table_height
    return lifted


def sample_lab_scene(key, family, split, *, seed=LAB_SCENE_SEED, settings=SamplingSettings(), bar=None,
                     held_out_phrasing=False, layout=LabLayout()):
    """One lab scene for a scene key. Raises ValueError if no valid placement is found."""
    def draw(field, low, high, attempt=0):
        return uniform(seed, key, field, low, high, attempt)

    bar = bar or _bar(seed, key, family)
    half_along, half_width, height = bar_extent(bar, family)
    jitter = CameraJitter()
    if settings.camera_jitter:
        def triple(field, bound):
            return tuple(round(draw(f'{field}_{axis}', -bound, bound), 5) for axis in 'xyz')
        jitter = CameraJitter(triple('external_offset_m', settings.external_offset_m),
                              triple('external_rotation_deg', settings.external_rotation_deg),
                              triple('wrist_offset_m', settings.wrist_offset_m),
                              triple('wrist_rotation_deg', settings.wrist_rotation_deg))
    view = _View(layout, jitter)

    for attempt in range(MAX_ATTEMPTS):
        x = round(draw('x_from_base_m', *TARGET_X_FROM_BASE_M, attempt), 4)
        y = round(draw('y_m', *TARGET_Y_M, attempt), 4)
        yaw = round(draw('yaw_deg', 0., 360., attempt), 1)
        if math.hypot(TARGET_X_FROM_BASE_M[1]-x, TARGET_Y_M[1]-abs(y)) < FAR_CORNER_CUT_M:
            continue
        corners = _corners(LAB_BASE_XY[0]+x, LAB_BASE_XY[1]+y, yaw, half_along, half_width, height)
        if _on_table(corners, layout) and view.contains(_lift(corners, layout)):
            break
    else:
        raise ValueError('no valid target placement for '+key)
    target_xy = (x, y)

    weights = np.cumsum(settings.obstacle_count_weights)
    if not math.isclose(weights[-1], 1., abs_tol=1e-9) or len(weights) != 3:
        raise ValueError('obstacle count weights must be three probabilities summing to 1')
    count = int(np.searchsorted(weights, draw('obstacle_count', 0., 1.), side='right'))
    obstacles = []
    for index in range(min(count, 2)):
        half = tuple(round(draw(f'obstacle{index}_half_{axis}_m', *limits), 4)
                     for axis, limits in zip('xyz', OBSTACLE_HALF_SIZE_M))
        radius = math.hypot(half[0], half[1])
        for attempt in range(MAX_ATTEMPTS):
            distance = draw(f'obstacle{index}_distance_m', *OBSTACLE_DISTANCE_M, attempt)
            bearing = math.radians(draw(f'obstacle{index}_bearing_deg', 0., 360., attempt))
            position = (round(x+distance*math.cos(bearing), 4), round(y+distance*math.sin(bearing), 4))
            turn = round(draw(f'obstacle{index}_yaw_deg', 0., 360., attempt), 1)
            if keep_out_clearance(bar, target_xy, yaw, position, half) < OBSTACLE_CLEARANCE_M:
                continue
            if any(math.hypot(position[0]-other.x_from_base_m, position[1]-other.y_m)
                   < radius+math.hypot(*other.half_size_m[:2])+OBSTACLE_GAP_M for other in obstacles):
                continue
            box = _corners(LAB_BASE_XY[0]+position[0], LAB_BASE_XY[1]+position[1], turn, half[0], half[1], 2*half[2])
            if _on_table(box, layout) and view.contains(_lift(box, layout)):
                obstacles.append(LabObstacle(position[0], position[1], turn, half))
                break
        else:
            raise ValueError(f'no valid placement for obstacle {index} of {key}')

    offset = tuple(round(draw(f'start_d{axis}_m', -settings.start_offset_m, settings.start_offset_m), 4)
                   for axis in 'xyz')
    start_yaw = round(draw('start_yaw_deg', -settings.start_yaw_deg, settings.start_yaw_deg), 2)
    return LabScene(key, family, split, bar, x, y, yaw, tuple(obstacles), offset, start_yaw, jitter,
                    settings.anti_roll, held_out_phrasing, layout)


OBJECT_KEEP_OUT_M = .05                # obstacle bounding circles stay this far from a parametric object's footprint


def object_corners(target, x, y, yaw_deg):
    """World corners (8 x 3, z from 0 = table top) of a parametric object's bounding box turned by yaw."""
    low, high = target.bounds()
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([(x+c*fx-s*fy, y+s*fx+c*fy, z) for z in (0., high[2]) for fx in (low[0], high[0])
                     for fy in (low[1], high[1])])


def object_keep_out_clearance(target, target_xy, yaw_deg, obstacle_xy, obstacle_half):
    """Gap from an obstacle's bounding circle to the object's footprint rectangle (object frame)."""
    low, high = target.bounds()
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    dx, dy = obstacle_xy[0]-target_xy[0], obstacle_xy[1]-target_xy[1]
    local_x, local_y = c*dx+s*dy, -s*dx+c*dy
    gap_x = max(low[0]-local_x, 0., local_x-high[0])
    gap_y = max(low[1]-local_y, 0., local_y-high[1])
    return math.hypot(gap_x, gap_y)-math.hypot(obstacle_half[0], obstacle_half[1])


def sample_object_scene(key, category, split, *, seed=LAB_SCENE_SEED, settings=SamplingSettings(), target=None,
                        held_out_phrasing=False, layout=LabLayout()):
    """One lab scene with a parametric object (robolab.objects), drawn like sample_lab_scene: placement range,
    on the table and in the picture, 0-2 obstacles, start offset and turn, camera mounting errors. Obstacles keep
    OBJECT_KEEP_OUT_M from the object's footprint. Raises ValueError if no valid placement is found."""
    from .lab_scene import LabObjectScene
    from .objects import CATEGORY_CLASSES

    def draw(field, low, high, attempt=0):
        return uniform(seed, key, field, low, high, attempt)

    target = target or CATEGORY_CLASSES[category].sample(key, seed)
    jitter = CameraJitter()
    if settings.camera_jitter:
        def triple(field, bound):
            return tuple(round(draw(f'{field}_{axis}', -bound, bound), 5) for axis in 'xyz')
        jitter = CameraJitter(triple('external_offset_m', settings.external_offset_m),
                              triple('external_rotation_deg', settings.external_rotation_deg),
                              triple('wrist_offset_m', settings.wrist_offset_m),
                              triple('wrist_rotation_deg', settings.wrist_rotation_deg))
    view = _View(layout, jitter)
    for attempt in range(MAX_ATTEMPTS):
        x = round(draw('x_from_base_m', *TARGET_X_FROM_BASE_M, attempt), 4)
        y = round(draw('y_m', *TARGET_Y_M, attempt), 4)
        yaw = round(draw('yaw_deg', 0., 360., attempt), 1)
        if math.hypot(TARGET_X_FROM_BASE_M[1]-x, TARGET_Y_M[1]-abs(y)) < FAR_CORNER_CUT_M:
            continue
        corners = object_corners(target, LAB_BASE_XY[0]+x, LAB_BASE_XY[1]+y, yaw)
        if _on_table(corners, layout) and view.contains(_lift(corners, layout)):
            break
    else:
        raise ValueError('no valid target placement for '+key)

    weights = np.cumsum(settings.obstacle_count_weights)
    if not math.isclose(weights[-1], 1., abs_tol=1e-9) or len(weights) != 3:
        raise ValueError('obstacle count weights must be three probabilities summing to 1')
    count = int(np.searchsorted(weights, draw('obstacle_count', 0., 1.), side='right'))
    obstacles = []
    for index in range(min(count, 2)):
        half = tuple(round(draw(f'obstacle{index}_half_{axis}_m', *limits), 4)
                     for axis, limits in zip('xyz', OBSTACLE_HALF_SIZE_M))
        radius = math.hypot(half[0], half[1])
        for attempt in range(MAX_ATTEMPTS):
            distance = draw(f'obstacle{index}_distance_m', *OBSTACLE_DISTANCE_M, attempt)
            bearing = math.radians(draw(f'obstacle{index}_bearing_deg', 0., 360., attempt))
            position = (round(x+distance*math.cos(bearing), 4), round(y+distance*math.sin(bearing), 4))
            turn = round(draw(f'obstacle{index}_yaw_deg', 0., 360., attempt), 1)
            if object_keep_out_clearance(target, (x, y), yaw, position, half) < OBJECT_KEEP_OUT_M:
                continue
            if any(math.hypot(position[0]-other.x_from_base_m, position[1]-other.y_m)
                   < radius+math.hypot(*other.half_size_m[:2])+OBSTACLE_GAP_M for other in obstacles):
                continue
            box = _corners(LAB_BASE_XY[0]+position[0], LAB_BASE_XY[1]+position[1], turn, half[0], half[1], 2*half[2])
            if _on_table(box, layout) and view.contains(_lift(box, layout)):
                obstacles.append(LabObstacle(position[0], position[1], turn, half))
                break
        else:
            raise ValueError(f'no valid placement for obstacle {index} of {key}')

    offset = tuple(round(draw(f'start_d{axis}_m', -settings.start_offset_m, settings.start_offset_m), 4)
                   for axis in 'xyz')
    start_yaw = round(draw('start_yaw_deg', -settings.start_yaw_deg, settings.start_yaw_deg), 2)
    return LabObjectScene(key, category, target.family, split, target, x, y, yaw, tuple(obstacles), offset, start_yaw,
                          jitter, held_out_phrasing, layout)


def scene_report(scene):
    """Placement facts a sampled scene must satisfy (used by tests and audits)."""
    half_along, half_width, height = bar_extent(scene.bar, scene.family)
    x, y = scene.target_world_xy()
    target = _corners(x, y, scene.yaw_deg, half_along, half_width, height)
    view = _View(scene.layout, scene.camera_jitter)
    rows = []
    for obstacle in scene.obstacles:
        ox, oy = LAB_BASE_XY[0]+obstacle.x_from_base_m, LAB_BASE_XY[1]+obstacle.y_m
        box = _corners(ox, oy, obstacle.yaw_deg, obstacle.half_size_m[0], obstacle.half_size_m[1],
                       2*obstacle.half_size_m[2])
        rows.append(dict(distance_m=math.hypot(obstacle.x_from_base_m-scene.x_from_base_m, obstacle.y_m-scene.y_m),
                         clearance_m=keep_out_clearance(scene.bar, (scene.x_from_base_m, scene.y_m), scene.yaw_deg,
                                                        (obstacle.x_from_base_m, obstacle.y_m), obstacle.half_size_m),
                         on_table=_on_table(box, scene.layout), in_view=view.contains(_lift(box, scene.layout))))
    return dict(far_corner_distance_m=math.hypot(TARGET_X_FROM_BASE_M[1]-scene.x_from_base_m,
                                                 TARGET_Y_M[1]-abs(scene.y_m)),
                target_on_table=_on_table(target, scene.layout),
                target_in_view=view.contains(_lift(target, scene.layout)), obstacles=rows)
