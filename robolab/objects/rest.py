"""Rest check of a dropped object (design 3.2): after settling it must stay put under the hold command."""
import math

import numpy as np

from .base import OBJECT_BODY, draw

SETTLE_TICKS = 12                 # 0.6 s to settle after the 1 mm drop
WINDOW_TICKS = 12                 # then 0.6 s that must be still
REST_MOVE_M = .001
REST_TURN_DEG = 1.
HOLD_ACTION = (0., 0., 0., 0., 0., 0., -1.)     # arm still, gripper open


def rest_placement(key, seed):
    """(x from base, y, yaw) on the object table, in the scene sampler's placement range."""
    from ..lab_sampling import FAR_CORNER_CUT_M, TARGET_X_FROM_BASE_M, TARGET_Y_M

    for attempt in range(100):
        x = round(draw(seed, key, f'rest_x_{attempt}', *TARGET_X_FROM_BASE_M), 4)
        y = round(draw(seed, key, f'rest_y_{attempt}', *TARGET_Y_M), 4)
        if math.hypot(TARGET_X_FROM_BASE_M[1]-x, TARGET_Y_M[1]-abs(y)) >= FAR_CORNER_CUT_M:
            return x, y, round(draw(seed, key, 'rest_yaw', 0., 360.), 1)
    raise ValueError('no placement found')


def rest_check(engine, osc, body=OBJECT_BODY):
    """Hold for SETTLE_TICKS, then the largest move and turn over WINDOW_TICKS against the settled pose."""
    adr = int(engine.model.joint(body+'_joint').qposadr[0])
    poses = []
    for _ in range(SETTLE_TICKS+WINDOW_TICKS):
        osc.step(list(HOLD_ACTION))
        poses.append(engine.data.qpos[adr:adr+7].copy())
    reference = poses[SETTLE_TICKS-1]
    move = max(float(np.linalg.norm(pose[:3]-reference[:3])) for pose in poses[SETTLE_TICKS:])
    turn = max(math.degrees(2*math.acos(min(1., abs(float(np.dot(pose[3:], reference[3:]))))))
               for pose in poses[SETTLE_TICKS:])
    return dict(move_m=move, turn_deg=turn, settled_z_m=float(reference[2]),
                at_rest=move < REST_MOVE_M and turn < REST_TURN_DEG)
