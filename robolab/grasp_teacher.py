"""Generic rule teacher (docs/DATA_GENERATOR_DESIGN.md section 4; phase A0-3).

Privileged: it reads the simulator's geometry. After the settle phase it
1. lists two-finger grasp candidates on every graspable part of the requested type from the shapes of the
   part's geoms (a box's side faces, a lying cylinder's diameter, an ellipsoid's width), at a few positions
   along the part and with both equivalent turns of the gripper;
2. checks each on a private copy of the model, with the arm placed by inverse kinematics along the approach
   and the gripper open: every robot part keeps its clearance (CLEARANCE_M) from the target, the tables and
   the obstacles; the wrist D455 body (which does not collide in the simulation) is checked too;
3. scores the feasible ones (near the part's centre, little turning, joints away from their limits) and
   builds timed moves: up to a safe height, above the grasp, down, close, lift, hold. Move times follow the
   distance; a whole episode fits MAX_TICKS (design decision 3);
4. in a seeded share of episodes (design decision 4) pushes the target aside or turns it for a moment
   during the move or the upper part of the descent, then carries on from wherever the arm is.

Its success rate is the harness's upper reference, not a model's performance. Tilted approaches and rim
grasps come with the objects that need them (phase A).
"""
from dataclasses import asdict, dataclass, field
import copy
import hashlib
import math

import numpy as np

MAX_PART_WIDTH_M = .07                  # design 3.2: the gripper opens 8 cm, 5 mm per side
PAD_HALF_LENGTH_M = .008                # pad centres stay this far inside the part's ends
GRASP_ABOVE_CENTRE_M = .004             # grip site above the geom centre, as the first datasets' teacher
POSITIONS = (-.5, 0., .5)               # along the part, fractions of the usable half length
PRE_GRASP_M = .15                       # above the grasp, along the approach
LIFT_M = .15
SAFE_ABOVE_TALLEST_M = .12              # moves above the scene stay this high over its tallest object
# Clearances checked with the arm placed along the approach and the gripper open, by (robot part, what).
# The arm, hand and camera follow the end effector, and near the robot table the controller lets it drift up
# to about 2 cm towards the base (A0-4b collection: a hand scraped the table's edge with 11 mm planned
# clearance, link 7 with 15 mm), so they keep 25 mm from tables and obstacles. Fingers must reach low
# parts, so they keep 2 mm from the table. An episode that still touches the environment is dropped.
CLEARANCE_M = {
    ('finger', 'target'): .002, ('finger', 'table'): .002, ('finger', 'obstacle'): .010,
    ('arm', 'target'): .005, ('arm', 'table'): .025, ('arm', 'obstacle'): .025,
    ('camera', 'target'): .010, ('camera', 'table'): .025, ('camera', 'obstacle'): .025,
}
MIN_JOINT_MARGIN_RAD = .02
PATH_SAMPLES = 5
RAISE_STEP_M = .003                     # the grasp moves up in these steps while its only problems are the
MAX_RAISE_M = .009                      # fingertips near the table or the hand near the part's top
RAISABLE = frozenset({'finger_table', 'arm_target'})
OBSTACLE_NEAR_M = .20                   # obstacles closer than this to the grasp lower its score
WRIST_CAMERA_BODY = 'lab_wrist_d455_body'

PERIOD_S = .05
SETTLE_S = .6
CLOSE_S = 1.
HOLD_S = 1.5
SPEED_M_S = .12
SLOW_SPEED_M_S = .08                    # the descent and the lift
TURN_RAD_S = .8
MIN_MOVE_S = .8
ARRIVE_S = .4                           # each move ends with the target held still for the controller
# Parametric objects (A3b): before closing, hold the grasp until the gripper is this close to it, at most
# MAX_ARRIVAL_WAIT_S. Near the robot a low grasp puts the wrist near its singularity (joint 6 near pi) and
# the gripper drifts up to 25 mm towards the base before the controller recovers; thin parts (a bottle's
# cap or neck) were pushed over by a finger closing that far off.
ARRIVAL_TOLERANCE_M = .003
MAX_ARRIVAL_WAIT_S = 2.
MAX_TICKS = 300                         # design decision 3

TEACHER_SEED = 20261130
CORRECTION_SHARE = .2                   # design decision 4
CORRECTION_OFFSET_M = (.02, .04)
CORRECTION_TURN_DEG = (10., 20.)
CORRECTION_HOLD_S = (.5, 1.)
TRANSIT_FRACTION = (.3, .7)             # where along the move to the grasp a correction starts
DESCENT_FRACTION = (.2, .4)             # upper part of the descent: fingertips stay above the part


def uniform(seed, key, field_name, low=0., high=1.):
    digest = hashlib.sha256(f'{seed}|{key}|{field_name}'.encode()).digest()
    return low+(high-low)*int.from_bytes(digest[:8], 'big')/2**64


def _unit(vector):
    vector = np.asarray(vector, float)
    return vector/np.linalg.norm(vector)


def grasp_rotation(closing):
    """Grip-site rotation for a vertical approach: fingers close along `closing`, the hand points down."""
    down = np.array([0., 0., -1.])
    closing = _unit(closing)
    return np.column_stack((closing, np.cross(down, closing), down))


def rotation_angle(first, second):
    cosine = (np.trace(np.asarray(first).T @ np.asarray(second))-1)/2
    return float(math.acos(max(-1., min(1., cosine))))


# ------------------------------------------------------------------------------------------------- geometry

def shape_options(kind, size, rotation):
    """Ways to hold one geom lying on the table: (closing axis, width, along axis, half length along).

    kind is a MuJoCo geom type name; rotation's columns are the geom axes in world coordinates. Only
    horizontal closing axes are listed (vertical approach)."""
    size = np.asarray(size, float)
    rotation = np.asarray(rotation, float)
    options = []
    if kind in ('box', 'ellipsoid'):
        for a in range(3):
            axis = rotation[:, a]
            if abs(axis[2]) > .5:
                continue
            for b in range(3):
                along = rotation[:, b]
                if b != a and abs(along[2]) <= .5:
                    options.append((_unit(axis[:2].tolist()+[0.]), 2*size[a], _unit(along[:2].tolist()+[0.]), size[b]))
    elif kind in ('cylinder', 'capsule'):
        axis = rotation[:, 2]
        radius, half = size[0], size[1]+(size[0] if kind == 'capsule' else 0.)
        if abs(axis[2]) < .5:
            along = _unit(axis[:2].tolist()+[0.])
            options.append((np.array([-along[1], along[0], 0.]), 2*radius, along, half))
        elif abs(axis[2]) > .9:
            for degrees in (0., 45., 90., 135.):
                angle = math.radians(degrees)
                closing = np.array([math.cos(angle), math.sin(angle), 0.])
                options.append((closing, 2*radius, np.array([-closing[1], closing[0], 0.]), 0.))
    elif kind == 'sphere':
        for degrees in (0., 45., 90., 135.):
            angle = math.radians(degrees)
            closing = np.array([math.cos(angle), math.sin(angle), 0.])
            options.append((closing, 2*size[0], np.array([-closing[1], closing[0], 0.]), 0.))
    return options


@dataclass(frozen=True)
class Candidate:
    part: str
    geom: str
    position: tuple                 # grip site, world
    closing: tuple                  # unit, horizontal
    width_m: float
    offset: float                   # along the part: fraction of the usable half length (0 = centre)
    turn_rad: float = 0.            # gripper turn from the pose at planning time

    @property
    def rotation(self):
        return grasp_rotation(self.closing)


def geom_candidates(part, geom, kind, size, centre, rotation, current_rotation):
    """Candidates on one geom (both gripper turns) and the widths that were too large."""
    result, too_wide = [], []
    for closing, width, along, half in shape_options(kind, size, rotation):
        if width > MAX_PART_WIDTH_M:
            too_wide.append(float(width))
            continue
        usable = max(0., half-PAD_HALF_LENGTH_M)
        for fraction in (POSITIONS if usable > 0 else (0.,)):
            position = np.asarray(centre, float)+along*fraction*usable+[0., 0., GRASP_ABOVE_CENTRE_M]
            for sign in (1., -1.):
                closing_axis = sign*closing
                turn = rotation_angle(current_rotation, grasp_rotation(closing_axis))
                result.append(Candidate(part, geom, tuple(round(float(v), 6) for v in position),
                                        tuple(round(float(v), 6) for v in closing_axis), round(float(width), 6),
                                        float(fraction), turn))
    return result, too_wide


def vertical_extent(kind, size, rotation):
    """Half height of a geom along the world vertical."""
    size, column = np.asarray(size, float), np.asarray(rotation, float)[2]
    if kind == 'box':
        return float(np.abs(column) @ size)
    if kind == 'ellipsoid':
        return float(np.linalg.norm(column*size))
    if kind == 'sphere':
        return float(size[0])
    if kind in ('cylinder', 'capsule'):
        axis_z = abs(column[2])
        extra = size[0] if kind == 'capsule' else 0.
        return float(size[0]*math.sqrt(max(0., 1-axis_z**2))+(size[1]+extra)*axis_z)
    return float(np.linalg.norm(size))


# ------------------------------------------------------------------------------------------------- timing

def move_ticks(distance, angle, speed):
    seconds = max(MIN_MOVE_S, distance/speed, angle/TURN_RAD_S)+ARRIVE_S
    return int(round(seconds/PERIOD_S))


@dataclass
class Move:
    name: str
    position: tuple                 # target grip-site position
    rotation: tuple                 # 3 x 3, row-major
    gripper_open: bool
    ticks: int
    hold_ticks: int = 0             # trailing ticks with the target held still
    correction: bool = False

    @property
    def target_rotation(self):
        return np.asarray(self.rotation, float).reshape(3, 3)


@dataclass
class Plan:
    candidate: Candidate
    score: float
    moves: list
    candidates_checked: int
    rejected: dict
    correction: dict = None
    settle_ticks: int = int(round(SETTLE_S/PERIOD_S))
    checks: dict = field(default_factory=dict)
    arrival_wait: bool = False      # hold the grasp until the gripper arrives before closing (objects)

    @property
    def ticks(self):
        return self.settle_ticks+sum(move.ticks for move in self.moves)

    def describe(self):
        start, schedule = self.settle_ticks, []
        for move in self.moves:
            schedule.append(dict(name=move.name, start_tick=start, ticks=move.ticks, correction=move.correction))
            start += move.ticks
        result = dict(candidate=asdict(self.candidate), score=round(self.score, 6), ticks=self.ticks,
                      candidates_checked=self.candidates_checked, rejected=self.rejected, correction=self.correction,
                      checks=self.checks, schedule=schedule)
        if self.arrival_wait:           # absent for the stepped bar, whose plan records stay as they were
            result['arrival_wait'] = dict(tolerance_m=ARRIVAL_TOLERANCE_M, max_s=MAX_ARRIVAL_WAIT_S)
        return result


class PlanningFailed(ValueError):
    def __init__(self, message, rejected, checked):
        super().__init__(message)
        self.rejected, self.checked = rejected, checked


def correction_settings(key, share=CORRECTION_SHARE, seed=TEACHER_SEED):
    """Seeded correction for one episode key, or None."""
    if share <= 0 or uniform(seed, key, 'correction') >= share:
        return None
    segment = 'transit' if uniform(seed, key, 'correction_segment') < .5 else 'descend'
    fraction = uniform(seed, key, 'correction_fraction', *(TRANSIT_FRACTION if segment == 'transit'
                                                           else DESCENT_FRACTION))
    kind = 'offset' if uniform(seed, key, 'correction_kind') < .5 else 'turn'
    sign = 1. if uniform(seed, key, 'correction_sign') < .5 else -1.
    magnitude = uniform(seed, key, 'correction_magnitude', *(CORRECTION_OFFSET_M if kind == 'offset'
                                                              else CORRECTION_TURN_DEG))
    hold = uniform(seed, key, 'correction_hold_s', *CORRECTION_HOLD_S)
    heading = uniform(seed, key, 'correction_heading_deg', 0., 360.)
    return dict(segment=segment, fraction=round(fraction, 4), kind=kind, sign=sign, magnitude=round(magnitude, 5),
                hold_s=round(hold, 3), heading_deg=round(heading, 2))


# ------------------------------------------------------------------------------------------------- checks

class Checker:
    """A private model copy where the arm is placed by IK and robot clearances are read from contacts.

    MuJoCo reports a contact for a pair closer than the larger of the two geoms' margins. Every robot geom gets
    the largest clearance as its margin and each reported distance is judged against its pair's clearance.
    The copy disables the midphase: its bounding-volume tree is built at compile time with the original zero
    margins, and with it a pair that is near but not touching is never reported (only penetration is).

    `exact` (the parametric objects of phase A): the reported distance is not used. MuJoCo 2.3.7 computes a
    mesh's distance to a box by penetrating the margin-inflated shapes (MPR), and for a thin, tall box (a cup
    wall) it was off by up to 20 mm, reporting a 5 mm gap as a 13 mm overlap. Whether the inflated shapes
    intersect is exact, so with `exact` the robot geoms' margin is set to each clearance in turn and a pair
    reported at margin c is closer than c. The stepped bar keeps the distance rule, so the a0 plans stay the
    same."""
    def __init__(self, model, data, robot, target_body, exact=False):
        import mujoco

        from .p3_contact import geoms_below

        self.mujoco = mujoco
        self.robot = robot
        self.model = copy.copy(model)
        self.robot_geoms = geoms_below(model, model.body('robot0_base').id)
        self.finger_geoms = set().union(*(geoms_below(model, int(model.jnt_bodyid[joint])) for joint in robot.gids))
        self.target_geoms = geoms_below(model, model.body(target_body).id)
        self.dynamic_geoms = set()
        for joint in range(model.njnt):
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                self.dynamic_geoms |= geoms_below(model, int(model.jnt_bodyid[joint]))
        self.camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, WRIST_CAMERA_BODY)
        if self.camera >= 0:
            self.robot_geoms.add(self.camera)
            self.model.geom_contype[self.camera] = self.model.geom_conaffinity[self.camera] = 1
        for geom in self.robot_geoms:
            self.model.geom_margin[geom] = max(CLEARANCE_M.values())
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        self.exact = exact
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = data.qpos
        opening = np.where(robot.gl[:, 1] > 0, robot.gl[:, 1], robot.gl[:, 0])
        self.data.qpos[robot.gq] = opening
        mujoco.mj_forward(self.model, self.data)

    def place(self, position, rotation, seed):
        """Arm joints for a grip-site pose (IK from `seed`); raises ValueError if out of reach."""
        from .lab_scene import solve_pose_ik

        self.data.qpos[self.robot.qadr] = seed
        joints = solve_pose_ik(self.model, self.data, self.robot, np.asarray(position, float),
                               np.asarray(rotation, float))
        self.data.qpos[self.robot.qadr] = joints
        self.mujoco.mj_forward(self.model, self.data)
        return joints

    def classify(self, contact):
        """(robot part, what) of a contact between the robot and anything else, or None."""
        pair = (int(contact.geom1), int(contact.geom2))
        robot = [g for g in pair if g in self.robot_geoms]
        if len(robot) != 1:
            return None
        own, other = robot[0], pair[1] if robot[0] == pair[0] else pair[0]
        what = 'target' if other in self.target_geoms else 'obstacle' if other in self.dynamic_geoms else 'table'
        who = 'camera' if own == self.camera else 'finger' if own in self.finger_geoms else 'arm'
        return who, what

    def problems(self):
        """Robot parts closer than their clearance to anything that is not the robot."""
        found = set()
        if self.exact:
            for clearance in sorted(set(CLEARANCE_M.values())):
                for geom in self.robot_geoms:
                    self.model.geom_margin[geom] = clearance
                self.mujoco.mj_collision(self.model, self.data)
                for index in range(self.data.ncon):
                    kind = self.classify(self.data.contact[index])
                    if kind is not None and CLEARANCE_M[kind] >= clearance:
                        found.add(f'{kind[0]}_{kind[1]}')
            for geom in self.robot_geoms:
                self.model.geom_margin[geom] = max(CLEARANCE_M.values())
            return found
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            kind = self.classify(contact)
            if kind is not None and contact.dist < CLEARANCE_M[kind]:
                found.add(f'{kind[0]}_{kind[1]}')
        return found

    def joint_margin(self, joints):
        low, high = self.robot.limits[:, 0], self.robot.limits[:, 1]
        return float(np.min(np.minimum(joints-low, high-joints)))


def _interpolate(start, end, count):
    return [np.asarray(start)+(np.asarray(end)-np.asarray(start))*k/count for k in range(1, count+1)]


def check_path(checker, waypoints, seed):
    """Place the arm along straight-line waypoints [(position, rotation, samples)]; returns
    (problems, joint margin, joints at the last waypoint)."""
    joints, margin, previous = np.asarray(seed, float), math.inf, None
    for position, rotation, samples in waypoints:
        points = _interpolate(previous[0], position, samples) if previous is not None and samples > 1 else [position]
        for point in points:
            try:
                joints = checker.place(point, rotation, joints)
            except ValueError:
                return {'unreachable'}, margin, joints
            margin = min(margin, checker.joint_margin(joints))
            if margin < MIN_JOINT_MARGIN_RAD:
                return {'joint_limit'}, margin, joints
            found = checker.problems()
            if found:
                return found, margin, joints
        previous = (position, rotation)
    return set(), margin, joints


# ------------------------------------------------------------------------------------------------- planning

def scene_top(model, data, geoms):
    return max(float(data.geom_xpos[g][2])+vertical_extent(_type_name(model, g), model.geom_size[g],
                                                            data.geom_xmat[g].reshape(3, 3)) for g in geoms)


def _type_name(model, geom):
    import mujoco
    return mujoco.mjtGeom(int(model.geom_type[geom])).name.removeprefix('mjGEOM_').lower()


def object_candidates(target, parts, part_type, model, data, current_rotation):
    """Candidates from a parametric object's grasp options (robolab.objects), both turns of the gripper,
    and the widths that were too large."""
    body = model.body(parts.body).id
    origin, rotation = data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()
    result, too_wide = [], []
    for part in parts.parts:
        if not part.graspable or part.part_type != part_type:
            continue
        for option in target.grasp_options(part.name):
            if option.width_m > MAX_PART_WIDTH_M:
                too_wide.append(option.width_m)
                continue
            position = origin+rotation @ np.asarray(option.position, float)
            closing = rotation @ np.asarray(option.closing, float)
            closing = _unit(closing[:2].tolist()+[0.])
            for sign in (1., -1.):
                turn = rotation_angle(current_rotation, grasp_rotation(sign*closing))
                result.append(Candidate(part.name, f'{parts.body}_{option.geom}',
                                        tuple(round(float(v), 6) for v in position),
                                        tuple(round(float(v), 6) for v in sign*closing), round(option.width_m, 6),
                                        option.preference, turn))
    return result, too_wide


def plan_grasp(engine, part_type, parts, *, key='', correction_share=CORRECTION_SHARE, seed=TEACHER_SEED,
               max_ticks=MAX_TICKS, target=None):
    """Choose and time a grasp of `part_type` from the current (settled) state. Raises PlanningFailed.

    `target` is the scene's parametric object (robolab.objects), if any: its grasp options are the candidates,
    the clearances are checked exactly and the grasp height is not raised (the options keep the pads inside
    the part). Without it (the stepped bar) the candidates come from the shapes of the part's geoms."""
    model, data, robot = engine.model, engine.data, engine.robot
    current_position = data.site_xpos[robot.site].copy()
    current_rotation = data.site_xmat[robot.site].reshape(3, 3).copy()
    candidates, rejected = [], {}
    if target is not None:
        candidates, too_wide = object_candidates(target, parts, part_type, model, data, current_rotation)
        if too_wide:
            rejected['width'] = len(too_wide)
    else:
        for part in parts.parts:
            if not part.graspable or part.part_type != part_type:
                continue
            for name in part.geoms:
                geom = model.geom(name).id
                found, too_wide = geom_candidates(part.name, name, _type_name(model, geom), model.geom_size[geom],
                                                  data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3),
                                                  current_rotation)
                candidates += found
                if too_wide:
                    rejected['width'] = rejected.get('width', 0)+len(too_wide)
    if not candidates:
        raise PlanningFailed(f'no candidate grasp for {part_type}', rejected or {'shape': 1}, 0)

    checker = Checker(model, data, robot, parts.body, exact=target is not None)
    obstacles = sorted(checker.dynamic_geoms-checker.target_geoms-checker.robot_geoms)
    safe_z = scene_top(model, data, checker.target_geoms | set(obstacles))+SAFE_ABOVE_TALLEST_M
    seed_joints = data.qpos[robot.qadr].copy()
    feasible = []
    raises = (0.,) if target is not None else np.arange(0., MAX_RAISE_M+1e-9, RAISE_STEP_M)
    for index, candidate in enumerate(sorted(candidates, key=lambda c: (abs(c.offset), c.turn_rad))):
        for raise_m in raises:
            lifted = tuple(round(float(v), 6) for v in np.asarray(candidate.position)+[0., 0., raise_m])
            trial = Candidate(candidate.part, candidate.geom, lifted, candidate.closing, candidate.width_m,
                              candidate.offset, candidate.turn_rad)
            problems, margin = check_candidate(checker, trial, current_position, current_rotation, safe_z, seed_joints)
            if not problems or not problems <= RAISABLE:
                break
        if problems:
            for problem in sorted(problems):
                rejected[problem] = rejected.get(problem, 0)+1
            continue
        nearest = min((float(np.linalg.norm(data.geom_xpos[g][:2]-np.asarray(trial.position[:2]))) for g in obstacles),
                      default=math.inf)
        score = (abs(trial.offset)+.5*trial.turn_rad+max(0., .3-margin)
                 + .5*max(0., OBSTACLE_NEAR_M-nearest)/OBSTACLE_NEAR_M)
        feasible.append((round(score, 9), index, trial, margin))
    if not feasible:
        raise PlanningFailed(f'no feasible grasp for {part_type}', rejected, len(candidates))
    score, _, candidate, margin = min(feasible)
    moves = build_moves(current_position, current_rotation, candidate, safe_z)
    correction = correction_settings(key, correction_share, seed) if key else None
    if correction:
        moves, correction = insert_correction(moves, correction, checker, seed_joints, current_position,
                                              current_rotation)
    plan = Plan(candidate, score, moves, len(candidates), rejected, correction,
                checks=dict(joint_margin_rad=round(margin, 4), safe_z_m=round(float(safe_z), 4)),
                arrival_wait=target is not None)
    if plan.ticks > max_ticks:
        plan = Plan(candidate, score, compress(moves, max_ticks-plan.settle_ticks), len(candidates), rejected,
                    correction, checks=plan.checks, arrival_wait=plan.arrival_wait)
        if plan.ticks > max_ticks:
            raise PlanningFailed('grasp does not fit the episode length', {'too_long': 1}, len(candidates))
    return plan


def check_candidate(checker, candidate, position, rotation, safe_z, seed_joints):
    """Place the arm along the candidate's approach: (problems, smallest joint-limit margin)."""
    grasp = np.asarray(candidate.position, float)
    target = candidate.rotation
    above = np.r_[grasp[:2], max(grasp[2]+PRE_GRASP_M, safe_z)]
    pre = grasp+[0., 0., PRE_GRASP_M]
    path = [(np.r_[position[:2], max(position[2], safe_z)], rotation, 1), (above, target, PATH_SAMPLES),
            (pre, target, 2), (grasp, target, PATH_SAMPLES)]
    problems, margin, _ = check_path(checker, path, seed_joints)
    return problems, margin


def build_moves(position, rotation, candidate, safe_z):
    grasp = np.asarray(candidate.position, float)
    target = candidate.rotation
    pre = grasp+[0., 0., PRE_GRASP_M]
    above = np.r_[grasp[:2], max(pre[2], safe_z)]
    moves, here = [], np.asarray(position, float)
    if here[2] < safe_z:
        up = np.r_[here[:2], safe_z]
        moves.append(Move('rise', tuple(up), tuple(rotation.ravel()), True, move_ticks(safe_z-here[2], 0., SPEED_M_S)))
        here = up
    moves.append(Move('transit', tuple(above), tuple(target.ravel()), True,
                      move_ticks(float(np.linalg.norm(above-here)), rotation_angle(rotation, target), SPEED_M_S)))
    if above[2]-pre[2] > 1e-6:
        moves.append(Move('approach', tuple(pre), tuple(target.ravel()), True,
                          move_ticks(float(above[2]-pre[2]), 0., SPEED_M_S)))
    moves.append(Move('descend', tuple(grasp), tuple(target.ravel()), True,
                      move_ticks(PRE_GRASP_M, 0., SLOW_SPEED_M_S)))
    moves.append(Move('close', tuple(grasp), tuple(target.ravel()), False, int(round(CLOSE_S/PERIOD_S)),
                      int(round(CLOSE_S/PERIOD_S))))
    lifted = grasp+[0., 0., LIFT_M]
    moves.append(Move('lift', tuple(lifted), tuple(target.ravel()), False, move_ticks(LIFT_M, 0., SLOW_SPEED_M_S)))
    moves.append(Move('hold', tuple(lifted), tuple(target.ravel()), False, int(round(HOLD_S/PERIOD_S)),
                      int(round(HOLD_S/PERIOD_S))))
    arrive = int(round(ARRIVE_S/PERIOD_S))
    for move in moves:
        if move.name not in ('close', 'hold'):
            move.hold_ticks = arrive
    return moves


def compress(moves, budget):
    """Shorten the moving part of free moves, longest first and never below MIN_MOVE_S, until all moves fit
    `budget` ticks (or none can shrink further)."""
    flexible = [move for move in moves if move.name not in ('close', 'hold')]
    minimum = int(round(MIN_MOVE_S/PERIOD_S))
    excess = sum(move.ticks for move in moves)-budget
    while excess > 0:
        movable = [move for move in flexible if move.ticks-move.hold_ticks > minimum]
        if not movable:
            break
        longest = max(movable, key=lambda move: move.ticks-move.hold_ticks)
        longest.ticks -= 1
        excess -= 1
    return moves


def insert_correction(moves, settings, checker, seed_joints, here, here_rotation):
    """Split the chosen move: go part of the way, deviate (offset or turn), then carry on to the original
    target. `here` is the grip site's pose when the moves start. The deviation is checked like the path; a
    correction that fails the check is dropped."""
    index = next((i for i, move in enumerate(moves) if move.name == settings['segment']), None)
    if index is None:
        return moves, dict(settings, dropped=['no_segment'])
    move = moves[index]
    start = np.asarray(moves[index-1].position if index else here, float)
    start_rotation = moves[index-1].target_rotation if index else np.asarray(here_rotation, float)
    goal = np.asarray(move.position, float)
    fraction = settings['fraction']
    middle = start+(goal-start)*fraction
    rotation = move.target_rotation
    deviated_position, deviated_rotation = middle.copy(), rotation
    if settings['kind'] == 'offset':
        motion = goal-start
        horizontal = np.r_[motion[:2], 0.]
        if np.linalg.norm(horizontal) > 1e-6 and settings['segment'] == 'transit':
            side = np.cross([0., 0., 1.], _unit(horizontal))
        else:
            angle = math.radians(settings['heading_deg'])
            side = np.array([math.cos(angle), math.sin(angle), 0.])
        deviated_position = middle+settings['sign']*settings['magnitude']*side
    else:
        from .lab_scene import _axis_rotation
        deviated_rotation = _axis_rotation((0., 0., 1.), settings['sign']*settings['magnitude']) @ rotation
    problems, _, _ = check_path(checker, [(start, start_rotation, 1), (middle, rotation, PATH_SAMPLES),
                                          (deviated_position, deviated_rotation, 2), (goal, rotation, PATH_SAMPLES)],
                                seed_joints)
    if problems:
        return moves, dict(settings, dropped=sorted(problems))
    motion_ticks = move.ticks-move.hold_ticks
    first = Move(move.name, tuple(middle), move.rotation, move.gripper_open, max(1, int(round(motion_ticks*fraction))))
    hold = int(round(settings['hold_s']/PERIOD_S))
    deviate = Move('correction_deviate', tuple(deviated_position), tuple(np.asarray(deviated_rotation).ravel()),
                   move.gripper_open, hold, 0, True)
    distance = float(np.linalg.norm(goal-deviated_position))
    turn = rotation_angle(deviated_rotation, rotation)
    recover = Move('correction_recover', move.position, move.rotation, move.gripper_open,
                   move_ticks(distance, turn, SLOW_SPEED_M_S if move.name == 'descend' else SPEED_M_S),
                   move.hold_ticks, True)
    return moves[:index]+[first, deviate, recover]+moves[index+1:], dict(settings, dropped=None)


# ------------------------------------------------------------------------------------------------- policy

def smoothstep(x):
    x = min(1., max(0., x))
    return x*x*(3.-2.*x)


def slerp_rotation(first, second, fraction):
    import mujoco
    q0, q1 = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q0, np.asarray(first, float).ravel())
    mujoco.mju_mat2Quat(q1, np.asarray(second, float).ravel())
    if q0 @ q1 < 0:
        q1 = -q1
    dot = min(1., float(q0 @ q1))
    angle = math.acos(dot)
    if angle < 1e-9:
        quat = q1
    else:
        quat = (math.sin((1-fraction)*angle)*q0+math.sin(fraction*angle)*q1)/math.sin(angle)
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quat/np.linalg.norm(quat))
    return matrix.reshape(3, 3)


class GraspTeacherPolicy:
    """The generic rule teacher as an evaluation policy (privileged): plans after the settle phase."""
    policy_id = 'grasp_teacher'
    privileged = True
    is_vla = False

    def __init__(self, correction_share=CORRECTION_SHARE, seed=TEACHER_SEED, max_ticks=MAX_TICKS):
        self.correction_share, self.seed, self.max_ticks = correction_share, seed, max_ticks
        self.plan = self.failure = None
        self.log = []

    def describe(self):
        result = dict(policy_id=self.policy_id, privileged=True, is_vla=False,
                      correction_share=self.correction_share, seed=self.seed, max_ticks=self.max_ticks,
                      note='generic rule teacher; reads simulator geometry; harness reference, not a learned policy')
        if self.plan is not None:
            result['plan'] = self.plan.describe()
            if self.plan.arrival_wait:
                result['plan']['arrival_wait']['waited_ticks'] = self.waited
        if self.failure is not None:
            result['planning_failure'] = self.failure
        return result

    def reset(self, context):
        self.context = context
        self.plan = self.failure = None
        self.log = []
        self.commands = self._commands()
        self.gripper = -1.
        self.waited = 0

    def _commands(self):
        context = self.context
        engine, osc = context.engine, context.osc
        for _ in range(int(round(SETTLE_S/PERIOD_S))):
            self.log.append(('settle', False))
            yield None, None, True
        try:
            self.plan = plan_grasp(engine, context.case.part, context.parts, key=context.case.case_id,
                                   correction_share=self.correction_share, seed=self.seed, max_ticks=self.max_ticks,
                                   target=getattr(context.case.scene, 'target', None))
        except PlanningFailed as error:
            self.failure = dict(message=str(error), rejected=error.rejected, candidates_checked=error.checked)
            return
        for index, move in enumerate(self.plan.moves):
            site = engine.robot.site
            if move.name == 'close' and self.plan.arrival_wait:
                goal = np.asarray(move.position, float)
                spare = self.max_ticks-len(self.log)-sum(later.ticks for later in self.plan.moves[index:])
                for _ in range(max(0, min(int(round(MAX_ARRIVAL_WAIT_S/PERIOD_S)), spare))):
                    if np.linalg.norm(engine.data.site_xpos[site]-goal) <= ARRIVAL_TOLERANCE_M:
                        break
                    self.waited += 1
                    self.log.append(('arrival_wait', False))
                    yield goal, move.target_rotation, True
            start = engine.data.site_xpos[site].copy()
            start_rotation = engine.data.site_xmat[site].reshape(3, 3).copy()
            goal, rotation = np.asarray(move.position, float), move.target_rotation
            motion = move.ticks-move.hold_ticks
            for step in range(move.ticks):
                fraction = smoothstep((step+1)/motion) if motion > 0 else 1.
                self.log.append((move.name, move.correction))
                yield start+(goal-start)*fraction, slerp_rotation(start_rotation, rotation, fraction), move.gripper_open

    def act(self, observation):
        command = next(self.commands, None)
        if command is None:
            return [[0.]*6+[self.gripper]]
        position, rotation, opening = command
        action = self.context.osc.action_toward(position, rotation, opening)
        self.gripper = float(action[6])
        return [action.tolist()]

    def close(self):
        pass
