"""P5 closed-loop evaluation of a policy on planned P4 scenes.

The simulator, scene, controller and contact sampler are the ones that recorded the P4-D
dataset. At every 50 ms tick the policy sees an observation built exactly like a row of the
training view (two canonical 224x224 RGB images, the 8-D openpi-style state, the instruction),
returns a chunk of normalized 7-D OSC_POSE actions, and the actions are executed one per tick.
The episode verdict uses the same contact evidence (PartEvidence) as the dataset, applied to
whatever the policy did; nothing about the policy's intent is assumed.

Policies:
- teacher / wrong_part_teacher: privileged rule teachers that read simulator geometry. They are
  harness checks (an upper reference and a part-confusion control), not models.
- adapter:<name>: any registered VlaAdapter (Mock, or a lab-side inference service) through the
  existing robolab.observation.v1 bridge. Images go as lossless PNG, so the model receives exactly the
  pixels a training-view row holds; runs configured before 2026-11-25 sent JPEG (quality 95) and keep
  doing so on --resume (see policy_image_encoding).
"""
from dataclasses import dataclass
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np

from .contact_store import canonical_json
from .p4_parts import PART_TABLE

CONFIG_SCHEMA = 'robolab.p5_eval_config.v1'
EPISODE_SCHEMA = 'robolab.p5_eval_episode.v1'
SUMMARY_SCHEMA = 'robolab.p5_eval_summary.v1'
OBSERVATION_LAYOUT = 'p4_training_view_v1'
# Lab scenes: observations like a row of the lab training view v2 (state in the robot base frame).
LAB_OBSERVATION_LAYOUT = 'lab_training_view_v2'
# v2: the pre-contact window ends one tick before the first sampled finger contact, because
#     contacts are sampled at the start of a tick and the touch can happen inside the previous tick.
METRICS_VERSION = 2
# v3 (lab scenes only): the arm or hand touching a table or an obstacle is a collision and fails the episode
#     (as it makes a recorded demonstration unusable); touching the target object is not counted.
LAB_METRICS_VERSION = 3
LAB_HORIZON = 300               # design decision 3: lab evaluations run 300 ticks
EVAL_SPLITS = ('test_instance', 'test_unseen')
SETTLE_TICKS = 12               # same rested-pose reference tick as the dataset metrics (0.6 s)
OBSTACLE_MOVED_M = .002
DISTURB_ROTATION_DEG = 1.
DISTURB_MOVE_M = .001
KEYFRAME_EVERY = 20
MAX_CHUNK = 32
RESULT_FILE = 'result.json'
TRACE_FILE = 'trace.jsonl'
TIMING_FILE = 'timing.json'
CAMERAS = ('agentview', 'robot0_eye_in_hand')
# How adapter policies receive images. PNG is lossless; JPEG (quality 95) is what every run before
# 2026-11-25 used, so an adapter policy_spec without the key means JPEG.
IMAGE_ENCODINGS = ('png', 'jpeg')
DEFAULT_IMAGE_ENCODING = 'png'
LEGACY_IMAGE_ENCODING = 'jpeg'
OBSTACLE_JOINT = 'p4_distractor_joint'


@dataclass
class EpisodeContext:
    """Handed to policy.reset(). Only privileged policies may touch engine/osc/parts."""
    engine: object
    osc: object
    case: object
    instruction: str
    language: str
    parts: object = PART_TABLE      # part table of the target object; case.part is one of its types
    execute_steps: int = 0          # actions executed from each chunk before the next query (0 = the whole chunk)


class EvalPolicy:
    policy_id = 'base'
    privileged = False
    is_vla = False

    def describe(self):
        return dict(policy_id=self.policy_id, privileged=self.privileged, is_vla=self.is_vla)

    def reset(self, context):
        pass

    def act(self, observation):
        raise NotImplementedError

    def close(self):
        pass


class TeacherPolicy(EvalPolicy):
    """The P4 rule teacher, queried one action per tick from the live simulator state."""
    privileged = True

    def __init__(self, aim='requested'):
        if aim not in ('requested', 'other'):
            raise ValueError('aim must be requested or other')
        self.aim = aim
        self.policy_id = 'teacher' if aim == 'requested' else 'wrong_part_teacher'

    def describe(self):
        return dict(super().describe(), aim=self.aim,
                    note='reads simulator part positions; harness reference, not a learned policy')

    def reset(self, context):
        from .p4_osc import OSC_PERIOD_S
        from .p4_parts import PartWaypoints

        parts = context.parts
        aimed = parts.aim_for(context.case.part) if self.aim == 'requested' else parts.wrong_aim_for(context.case.part)
        self.osc = context.osc
        self.commands = PartWaypoints(context.engine, aimed, align_yaw=True, parts=parts).commands(OSC_PERIOD_S)
        self.gripper = -1.

    def act(self, observation):
        command = next(self.commands, None)
        if command is None:
            # Past the scripted path: keep the pose and the last gripper command.
            return [[0.]*6+[self.gripper]]
        _, position, rotation, opening = command
        action = self.osc.action_toward(position, rotation, opening)
        self.gripper = float(action[6])
        return [action.tolist()]


def encode_jpeg(rgb, quality=95):
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, 'JPEG', quality=quality)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def encode_png(rgb):
    """Lossless and deterministic: PIL's PNG writer stores no timestamp, so equal pixels give equal bytes."""
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, 'PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')


IMAGE_ENCODERS = {'png': ('png_base64', encode_png), 'jpeg': ('jpeg_base64', encode_jpeg)}


def policy_image_encoding(spec):
    """Image encoding an adapter policy_spec asks for; specs written before the key existed mean JPEG."""
    return spec.get('image_encoding', LEGACY_IMAGE_ENCODING) if spec.get('kind') == 'adapter' else None


def bridge_observation(observation, observation_id, image_encoding=DEFAULT_IMAGE_ENCODING, execute_steps=0):
    """robolab.observation.v1 for VlaAdapter / HTTP services. Extra keys describe the layout.

    execute_steps (when not 0) tells the service how many leading actions of the chunk will be executed; the
    openpi bridge applies its arm range rule to those only (robolab-action-bounds-v3)."""
    label, encode = IMAGE_ENCODERS[image_encoding]
    bridged = {'schema': 'robolab.observation.v1', 'observation_id': observation_id,
               'instruction': observation['instruction'], 'sim_time': observation['time_s'],
               'images': {name: {'encoding': label, 'width': 224, 'height': 224, 'origin': 'top_left',
                                 'data': encode(observation['images'][name])} for name in CAMERAS},
               'proprio': [float(x) for x in observation['state']], 'joints': [float(x) for x in observation['joints']],
               'calibration': observation['calibration'], 'state_layout': observation.get('layout', OBSERVATION_LAYOUT),
               'image_convention': 'canonical_top_left', 'action_space': observation['action_space'],
               'episode_tick': observation['tick']}
    if execute_steps:
        bridged['execute_steps'] = int(execute_steps)
    return bridged


class AdapterPolicy(EvalPolicy):
    """Wrap a registered VlaAdapter (MockPolicy, OpenVLA-OFT service, pi05 adapter)."""
    def __init__(self, name, image_encoding=DEFAULT_IMAGE_ENCODING, **configuration):
        from .policy import create_vla_adapter
        if image_encoding not in IMAGE_ENCODINGS:
            raise ValueError('image_encoding must be one of '+', '.join(IMAGE_ENCODINGS))
        self.name = name
        self.policy_id = 'adapter:'+name
        self.image_encoding = image_encoding
        self.adapter = create_vla_adapter(name, **configuration)
        self.status = self.adapter.load()
        self.is_vla = bool(self.status.get('real_model')) and bool(self.status.get('model_loaded'))
        self.sequence = 0
        self.execute_steps = 0
        self.last_response = {}

    def describe(self):
        return dict(super().describe(), adapter=self.name, adapter_status=self.status,
                    action_space=self.adapter.action_space, image_encoding=self.image_encoding)

    def reset(self, context):
        # every request says how much of its chunk the episode executes (the service checks those steps only)
        self.execute_steps = context.execute_steps

    def act(self, observation):
        self.sequence += 1
        result = self.adapter.predict(bridge_observation(observation, self.sequence, self.image_encoding,
                                                         self.execute_steps))
        self.last_response = {key: result.get(key) for key in ('is_mock', 'real_inference', 'source')}
        return result['actions']

    def close(self):
        self.adapter.close()


def make_policy(spec):
    kind = spec['kind']
    if kind == 'teacher':
        return TeacherPolicy('requested')
    if kind == 'wrong_part_teacher':
        return TeacherPolicy('other')
    if kind == 'grasp_teacher':
        from .grasp_teacher import CORRECTION_SHARE, GraspTeacherPolicy
        return GraspTeacherPolicy(correction_share=spec.get('correction_share', CORRECTION_SHARE))
    if kind == 'adapter':
        configuration = {}
        if spec.get('endpoint'):
            configuration.update(endpoint=spec['endpoint'], timeout=spec.get('timeout', 10))
        return AdapterPolicy(spec['adapter'], image_encoding=policy_image_encoding(spec), **configuration)
    raise ValueError('Unknown policy kind: '+str(kind))


def policy_spec(text, endpoint='', timeout=10., image_encoding=DEFAULT_IMAGE_ENCODING):
    if text in ('teacher', 'wrong_part_teacher', 'grasp_teacher'):
        return dict(kind=text)
    if text.startswith('adapter:') and len(text) > 8:
        if image_encoding not in IMAGE_ENCODINGS:
            raise ValueError('image_encoding must be one of '+', '.join(IMAGE_ENCODINGS))
        return dict(kind='adapter', adapter=text[8:], endpoint=endpoint, timeout=timeout,
                    image_encoding=image_encoding)
    raise ValueError('policy must be teacher, wrong_part_teacher, grasp_teacher or adapter:<name>')


class Observer:
    """Build training-view observations from the live (pre-action) simulator state.

    The P4 layout gives the state in world coordinates (the first datasets); the lab layout gives it in the
    robot base frame with the lab training view's own reader, so training rows and observations match."""
    def __init__(self, engine, instruction, language, layout=OBSERVATION_LAYOUT):
        import mujoco
        from .p4_osc import ACTION_SPACE

        self.mujoco = mujoco
        self.engine = engine
        self.instruction = instruction
        self.language = language
        self.action_space = ACTION_SPACE
        self.layout = layout
        if layout == LAB_OBSERVATION_LAYOUT:
            from .lab_export import BaseStateReader
            self.state = BaseStateReader(engine.base_xml)
        elif layout == OBSERVATION_LAYOUT:
            from .p4_dataset_export import StateReader
            self.state = StateReader(engine.base_xml)
        else:
            raise ValueError(f'unknown observation layout {layout!r}')
        self.shadow = mujoco.MjData(engine.model)

    def __call__(self, tick, time_s):
        data, shadow, model = self.engine.data, self.shadow, self.engine.model
        # Same steps as the dataset's solver-pose restore: the state the next action is applied to.
        shadow.time = data.time
        shadow.qpos[:] = data.qpos
        shadow.qvel[:] = data.qvel
        shadow.ctrl[:] = data.ctrl
        self.mujoco.mj_kinematics(model, shadow)
        self.mujoco.mj_comPos(model, shadow)
        self.mujoco.mj_camlight(model, shadow)
        state, joints = self.state(data.qpos)[:2]
        return dict(tick=tick, time_s=time_s, instruction=self.instruction, language=self.language,
                    images=self.engine.camera_rgb(shadow), state=state, joints=joints, layout=self.layout,
                    calibration=self.engine.camera_calibration(shadow), action_space=self.action_space)


class Reference:
    """Recorded dataset episode (raw trace + exported training view) to compare tick by tick."""
    def __init__(self, dataset_root, case_id, export_index):
        import h5py

        directory = dataset_root/'episodes'/case_id
        self.trace = [json.loads(line) for line in (directory/'actions_and_contacts.jsonl').read_bytes().splitlines()]
        self.outcome = json.loads((directory/'manifest.json').read_bytes())['outcome']
        self.images = self.state = None
        if case_id in export_index:
            path, demo = export_index[case_id]
            with h5py.File(path, 'r') as handle:
                group = handle['data'][demo]
                self.state = group['obs/state'][()]
                self.images = {'agentview': group['obs/agentview_rgb'][()],
                               'robot0_eye_in_hand': group['obs/eye_in_hand_rgb'][()]}
        self.first = dict(action=None, qpos=None, image=None, state=None)
        self.compared = dict(action=0, qpos=0, image=0, state=0)

    def _note(self, key, tick, equal):
        self.compared[key] += 1
        if not equal and self.first[key] is None:
            self.first[key] = tick

    def check(self, tick, observation, action, qpos_after):
        if tick >= len(self.trace):
            return
        row = self.trace[tick]
        self._note('action', tick, list(action) == row['action_normalized_7d'])
        self._note('qpos', tick, np.array_equal(qpos_after, row['qpos_after']))
        if self.images is not None:
            self._note('image', tick, all(np.array_equal(observation['images'][name], self.images[name][tick])
                                          for name in CAMERAS))
            self._note('state', tick, np.array_equal(observation['state'], self.state[tick]))

    def report(self, outcome, ticks, metrics=None):
        complete = ticks == len(self.trace) and self.compared['action'] == len(self.trace)
        identical = complete and all(value is None for value in self.first.values())
        # Physics only (actions, qpos, verdict): what an appearance variant must leave unchanged.
        physics = complete and self.first['action'] is None and self.first['qpos'] is None
        return dict(reference_ticks=len(self.trace), compared=self.compared, first_divergence_tick=self.first,
                    exported_view_compared=self.images is not None,
                    outcome_equal=outcome == self.outcome, identical=identical and outcome == self.outcome,
                    physics_identical=physics and outcome == self.outcome)


class LabReference(Reference):
    """Recorded lab episode (v2 trace + lab training view) to compare tick by tick.

    The recording stops when the teacher's plan ends; the evaluation runs its full horizon, so the ticks the
    recording covers are compared, and the verdict (success) instead of the whole outcome, which also counts
    how long the object was held."""
    def __init__(self, dataset_root, case_id, export_index):
        directory = dataset_root/'episodes'/case_id
        self.trace = [json.loads(line) for line in (directory/'trace.jsonl').read_bytes().splitlines()]
        manifest = json.loads((directory/'manifest.json').read_bytes())
        self.outcome, self.success = manifest['outcome'], manifest['metrics']['success']
        self.images = self.state = None
        if case_id in export_index:
            import h5py

            path, demo = export_index[case_id]
            with h5py.File(path, 'r') as handle:
                group = handle['data'][demo]
                self.state = group['obs/state'][()]
                self.images = {'agentview': group['obs/agentview_rgb'][()],
                               'robot0_eye_in_hand': group['obs/eye_in_hand_rgb'][()]}
        self.first = dict(action=None, qpos=None, image=None, state=None)
        self.compared = dict(action=0, qpos=0, image=0, state=0)

    def check(self, tick, observation, action, qpos_after):
        if tick >= len(self.trace):
            return
        row = self.trace[tick]
        self._note('action', tick, list(action) == row['action'])
        self._note('qpos', tick, np.array_equal(qpos_after, row['qpos_after']))
        if self.images is not None:
            self._note('image', tick, all(np.array_equal(observation['images'][name], self.images[name][tick])
                                          for name in CAMERAS))
            self._note('state', tick, np.array_equal(observation['state'], self.state[tick]))

    def report(self, outcome, ticks, metrics=None):
        complete = ticks >= len(self.trace) and self.compared['action'] == len(self.trace)
        verdict = metrics is not None and metrics['success'] == self.success
        identical = complete and verdict and all(value is None for value in self.first.values())
        physics = complete and verdict and self.first['action'] is None and self.first['qpos'] is None
        return dict(reference_ticks=len(self.trace), compared=self.compared, first_divergence_tick=self.first,
                    exported_view_compared=self.images is not None, verdict_equal=verdict,
                    identical=identical, physics_identical=physics)


def export_case_index(dataset_root):
    """case_id -> (hdf5 path, demo group) over the exported training view (P4 or lab v2), if present."""
    import h5py

    index = {}
    export = dataset_root/'export'
    for path in sorted(export.glob('p4_osc_*.hdf5'))+sorted(export.glob('lab_*.hdf5')):
        with h5py.File(path, 'r') as handle:
            for name in handle['data']:
                index[handle['data'][name].attrs['case_id']] = (path, name)
    return index


def _quat_to_mat(quat):
    """Same formula as MuJoCo's mju_quat2Mat (w, x, y, z), so metrics need NumPy only."""
    w, x, y, z = (float(v) for v in quat)
    if (w, x, y, z) == (1., 0., 0., 0.):
        return np.eye(3)
    ww, xx, yy, zz = w*w, x*x, y*y, z*z
    wx, wy, wz, xy, xz, yz = w*x, w*y, w*z, x*y, x*z, y*z
    return np.array([[ww+xx-yy-zz, 2*(xy-wz), 2*(xz+wy)],
                     [2*(xy+wz), ww-xx+yy-zz, 2*(yz-wx)],
                     [2*(xz-wy), 2*(yz+wx), ww-xx-yy+zz]])


def _rotation_deg(model_quat_ref, quat):
    cosine = (np.trace(_quat_to_mat(model_quat_ref).T @ _quat_to_mat(quat))-1)/2
    return float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))


def episode_metrics(case, outcome, rows, error=None, parts=PART_TABLE, lab=False):
    """Policy-agnostic verdict from the per-tick trace and the dataset's contact evidence.

    case.part is the requested part type; the outcome lists part names of `parts`. Any part of another
    type counts as the wrong part. With `lab` (a lab-scene evaluation, metrics v3) every row carries the arm
    and hand contacts ('arm_contacts'); one with anything but the target object is a collision and fails
    the episode.
    """
    ticks = len(rows)
    rested = rows[min(SETTLE_TICKS, ticks)-1] if ticks else None
    obstacle_moved = 0.
    disturb_angle = disturb_move = 0.
    first_contact = next((row['tick'] for row in rows if row['finger_target_contacts']), None)
    if rested is not None:
        # Lab scenes record every obstacle ('obstacle_positions_m', possibly none); the first datasets'
        # floor scenes have exactly one ('obstacle_position_m').
        several = 'obstacle_positions_m' in rested
        reference_obstacle = np.asarray(rested['obstacle_positions_m' if several else 'obstacle_position_m'])
        reference_target = rested['target_pose']
        for row in rows[SETTLE_TICKS:]:
            if several:
                shift = np.asarray(row['obstacle_positions_m']).reshape(-1, 3)-reference_obstacle.reshape(-1, 3)
                obstacle_moved = max([obstacle_moved, *np.linalg.norm(shift, axis=1).tolist()])
            else:
                obstacle_moved = max(obstacle_moved, float(np.linalg.norm(np.asarray(row['obstacle_position_m'])
                                                                           - reference_obstacle)))
            if first_contact is not None and row['tick'] >= first_contact-1:
                continue
            disturb_move = max(disturb_move, float(np.linalg.norm(np.asarray(row['target_pose'][:3])
                                                                   - reference_target[:3])))
            disturb_angle = max(disturb_angle, _rotation_deg(reference_target[3:], row['target_pose'][3:]))
    part = case.part
    others = parts.other_names(part)
    part_hit = any(parts.answers(name, part) for name in outcome['contacted_parts'])
    wrong_part = any(name in others for name in outcome['contacted_parts'])
    requested_held = any(parts.answers(name, part) for name in outcome['held_parts'])
    other_held = any(name in others for name in outcome['held_parts'])
    arm_ticks = environment_ticks = 0
    if lab:
        target_geoms = {geom for part in parts.parts for geom in part.geoms}
        arm_ticks = sum(bool(row['arm_contacts']) for row in rows)
        environment_ticks = sum(any(other not in target_geoms for _, other in row['arm_contacts']) for row in rows)
    collision = outcome['finger_obstacle_frames'] > 0 or obstacle_moved >= OBSTACLE_MOVED_M or environment_ticks > 0
    success = (error is None and requested_held and not other_held
               and outcome['finger_obstacle_frames'] == 0 and obstacle_moved < OBSTACLE_MOVED_M
               and environment_ticks == 0)
    reasons = []
    if error is not None:
        reasons.append(error['kind'])
    if not part_hit:
        reasons.append('requested_part_not_contacted')
    if wrong_part:
        reasons.append('other_part_contacted')
    if not outcome['lifted']:
        reasons.append('not_lifted')
    if not requested_held:
        reasons.append('requested_part_not_held')
    if other_held:
        reasons.append('other_part_held')
    if outcome['finger_obstacle_frames']:
        reasons.append('finger_obstacle_contact')
    if obstacle_moved >= OBSTACLE_MOVED_M:
        reasons.append('obstacle_moved')
    if environment_ticks:
        reasons.append('arm_environment_contact')
    match = outcome['first_match_sample_index']
    actions = np.asarray([row['action'] for row in rows], float) if rows else np.zeros((0, 7))
    metrics = dict(metrics_version=LAB_METRICS_VERSION if lab else METRICS_VERSION, ticks=ticks, success=success,
                   part_hit=part_hit,
                   wrong_part_contacted=wrong_part, lifted=outcome['lifted'], collision=collision,
                   any_part_contacted=bool(outcome['contacted_parts']),
                   finger_obstacle_frames=outcome['finger_obstacle_frames'], obstacle_max_displacement_m=obstacle_moved,
                   first_finger_target_contact_tick=first_contact,
                   target_disturbed_before_contact=(disturb_angle >= DISTURB_ROTATION_DEG or disturb_move >= DISTURB_MOVE_M),
                   pre_contact_target_rotation_deg=disturb_angle, pre_contact_target_displacement_m=disturb_move,
                   time_to_success_s=None if match is None or not success else round((match+1)*.05, 6),
                   saturated_action_ticks=int(np.any(np.abs(actions[:, :6]) >= 1., axis=1).sum()) if rows else 0,
                   failure_reasons=[] if success else reasons)
    if lab:
        metrics.update(arm_contact_ticks=arm_ticks, arm_environment_ticks=environment_ticks,
                       arm_environment_contact=environment_ticks > 0)
    return metrics


def run_eval_episode(engine, case, policy, directory, *, language='en', horizon=None, execute_steps=0,
                     keyframe_every=KEYFRAME_EVERY, reference=None, anti_roll=False, appearance=(), parts=PART_TABLE):
    """Run one closed-loop episode and write result.json, trace.jsonl, timing.json, keyframes/."""
    from PIL import Image

    from .p4_osc import OSC_PERIOD_S
    from .p4_osc_recording import TICKS
    from .p4_parts import PartEvidence
    from .p5_variation import load_eval_scene
    from .policy import validate_actions

    obstacle_joints = getattr(case.scene, 'obstacle_joints', None)      # lab scenes: 0-2 obstacles
    lab = obstacle_joints is not None
    horizon = horizon or (LAB_HORIZON if lab else TICKS)
    if horizon <= SETTLE_TICKS:
        raise ValueError('horizon must exceed the settle reference tick')
    parts.check_requested(case.part)
    if lab and language != 'en':
        raise ValueError('lab cases have English instructions only')
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    osc, variant = load_eval_scene(engine, case.scene, anti_roll=anti_roll, appearance=appearance)
    model = engine.model
    parts.check_model(model)
    instruction = case.instruction_en if language == 'en' else case.instruction_zh
    observe = Observer(engine, instruction, language, LAB_OBSERVATION_LAYOUT if lab else OBSERVATION_LAYOUT)
    target = int(model.joint(parts.body+'_joint').qposadr[0])
    qadr_z = target+2
    if obstacle_joints is None:
        obstacle = int(model.joint(OBSTACLE_JOINT).qposadr[0])
    else:
        from .lab_recording import robot_environment_contacts
        from .p3_contact import geoms_below
        obstacles = [int(model.joint(name).qposadr[0]) for name in obstacle_joints]
        robot_geoms = geoms_below(model, model.body('robot0_base').id)
        finger_geoms = set().union(*(geoms_below(model, int(model.jnt_bodyid[j])) for j in engine.robot.gids))
    evidence = PartEvidence(case.part, float(engine.data.qpos[qadr_z]), sample_period_s=OSC_PERIOD_S, parts=parts)
    initial_sha = hashlib.sha256(canonical_json(engine.data.qpos.tolist())).hexdigest()
    policy.reset(EpisodeContext(engine, osc, case, instruction, language, parts, execute_steps))
    rows, queue, queries, latencies = [], [], 0, []
    error = None
    keyframes = []
    if keyframe_every:
        (directory/'keyframes').mkdir()
    with (directory/TRACE_FILE).open('xb') as trace:
        for tick in range(horizon):
            time_s = round(tick*OSC_PERIOD_S, 9)
            observation = observe(tick, time_s)
            queried = not queue
            if queried:
                began = time.perf_counter()
                try:
                    chunk = validate_actions(policy.act(observation))
                    if len(chunk) > MAX_CHUNK:
                        raise ValueError('action chunk too long')
                    if any(abs(x) > 1. for row in chunk for x in row):
                        raise ValueError('action outside [-1, 1]')
                except Exception as exception:
                    error = dict(kind='policy_error', tick=tick, message=str(exception)[:500])
                    break
                latencies.append(time.perf_counter()-began)
                queries += 1
                queue = chunk[:execute_steps] if execute_steps else chunk
            action = queue.pop(0)
            try:
                sample = osc.step(action)
            except Exception as exception:
                error = dict(kind='simulation_error', tick=tick, message=str(exception)[:500])
                break
            observed = evidence.observe(sample, sample['state_at_solver']['qpos'][qadr_z])
            qpos = engine.data.qpos
            placed = (dict(obstacle_position_m=qpos[obstacle:obstacle+3].tolist()) if obstacle_joints is None else
                      dict(obstacle_positions_m=[qpos[address:address+3].tolist() for address in obstacles],
                           arm_contacts=robot_environment_contacts(model, engine.data, robot_geoms, finger_geoms)))
            row = dict(tick=tick, queried=queried, action=action, state=observation['state'].tolist(),
                       target_pose=qpos[target:target+7].tolist(), **placed,
                       actual_part=observed['actual_part'], per_finger_parts=observed['per_finger_parts'],
                       lift_m=observed['lift_m'], obstacle_contacts=observed['obstacle_contacts'],
                       finger_target_contacts=sum(c['pair_role'] == 'finger_target' and c['load_bearing']
                                                  for c in sample['contacts']))
            trace.write(canonical_json(row)+b'\n')
            rows.append(row)
            if reference is not None:
                reference.check(tick, observation, action, qpos)
            if keyframe_every and (tick % keyframe_every == 0 or tick == horizon-1):
                names = {}
                for camera in CAMERAS:
                    relative = f'keyframes/{tick:04d}_{camera}.png'
                    Image.fromarray(observation['images'][camera]).save(directory/relative)
                    names[camera] = relative
                keyframes.append(dict(tick=tick, actual_part=observed['actual_part'], lift_m=observed['lift_m'],
                                      files=names))
    outcome = evidence.result()
    metrics = episode_metrics(case, outcome, rows, error, parts, lab=lab)
    result = dict(schema=EPISODE_SCHEMA, status='finished', case=case.describe(), policy=policy.describe(),
                  language=language, instruction=instruction, horizon=horizon, execute_steps=execute_steps,
                  observation_layout=observe.layout, action_space=observe.action_space, scene_variant=variant,
                  initial_qpos_sha256=initial_sha, outcome=outcome, metrics=metrics, error=error,
                  policy_queries=queries, keyframes=keyframes,
                  reference=None if reference is None else reference.report(outcome, len(rows), metrics=metrics))
    if lab:
        result['part_table'] = parts.describe()         # metrics can be recomputed from the files alone
    (directory/RESULT_FILE).write_bytes(canonical_json(result)+b'\n')
    timing = dict(wall_s=round(time.monotonic()-started, 3), policy_queries=queries,
                  mean_policy_latency_ms=round(1000*float(np.mean(latencies)), 3) if latencies else None,
                  max_policy_latency_ms=round(1000*float(np.max(latencies)), 3) if latencies else None)
    (directory/TIMING_FILE).write_bytes(canonical_json(timing)+b'\n')
    return result


# ----------------------------------------------------------------------------- aggregation

def wilson(successes, total, z=1.959964):
    """95 % Wilson score interval; (None, None) for an empty group."""
    if total == 0:
        return None, None
    p = successes/total
    denominator = 1+z*z/total
    center = (p+z*z/(2*total))/denominator
    half = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return max(0., center-half), min(1., center+half)


RATE_KEYS = ('success', 'part_hit', 'wrong_part_contacted', 'lifted', 'collision', 'target_disturbed_before_contact')
LAB_RATE_KEYS = RATE_KEYS+('arm_environment_contact',)


def group_stats(rows):
    total = len(rows)
    stats = dict(episodes=total, errors=sum(row['error'] is not None for row in rows))
    lab = any('arm_environment_contact' in row['metrics'] for row in rows)
    for key in LAB_RATE_KEYS if lab else RATE_KEYS:
        count = sum(bool(row['metrics'][key]) for row in rows)
        low, high = wilson(count, total)
        stats[key] = dict(count=count, rate=count/total if total else None, ci95=[low, high])
    contacted = [row for row in rows if row['metrics']['any_part_contacted']]
    hits = sum(row['metrics']['part_hit'] and not row['metrics']['wrong_part_contacted'] for row in contacted)
    low, high = wilson(hits, len(contacted))
    stats['part_accuracy_given_contact'] = dict(count=hits, of=len(contacted),
                                                rate=hits/len(contacted) if contacted else None, ci95=[low, high])
    times = [row['metrics']['time_to_success_s'] for row in rows if row['metrics']['time_to_success_s'] is not None]
    stats['mean_time_to_success_s'] = float(np.mean(times)) if times else None
    reasons = {}
    for row in rows:
        for reason in row['metrics']['failure_reasons']:
            reasons[reason] = reasons.get(reason, 0)+1
    stats['failure_reasons'] = dict(sorted(reasons.items()))
    return stats


def summarize(rows):
    def by(key):
        groups = {}
        for row in rows:
            groups.setdefault(key(row), []).append(row)
        return {name: group_stats(group) for name, group in sorted(groups.items())}

    summary = dict(overall=group_stats(rows),
                   by_split=by(lambda row: row['case']['split']),
                   by_family=by(lambda row: row['case']['family']),
                   by_part=by(lambda row: row['case']['part']),
                   by_phrasing=by(lambda row: row['case']['instruction']['phrasing']),
                   by_split_phrasing=by(lambda row: row['case']['split']+'/'+row['case']['instruction']['phrasing']))
    if rows and all('category' in row['case'] for row in rows):         # lab datasets (design section 8)
        summary.update(by_category=by(lambda row: row['case']['category']),
                       by_category_part=by(lambda row: row['case']['category']+'/'+row['case']['part']))
    return summary


def read_json(path):
    return json.loads(Path(path).read_bytes())


def publish_json(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_bytes(canonical_json(value)+b'\n')
    temporary.replace(path)


def is_lab_dataset(dataset_root):
    path = Path(dataset_root)/'plan.json'
    return path.is_file() and read_json(path).get('schema') == 'robolab.lab_dataset_plan.v2'


def select_lab_cases(dataset_root, splits, scene_set='dataset'):
    """A collected lab dataset: the member episodes of the chosen splits in plan order (scenes the teacher
    could not grasp were replaced by reserves), then the blocked controls if 'control' is chosen."""
    from .lab_collection import load_plan
    from .lab_dataset import canonical_digest

    if scene_set != 'dataset':
        raise ValueError('lab datasets have no extended scene set')
    index = read_json(Path(dataset_root)/'result.json')
    if not index.get('passed'):
        raise ValueError('the lab collection did not pass its gate (result.json)')
    document, cases, controls = load_plan(dataset_root)
    members = {case_id for split in splits for case_id in index['members'].get(split, [])}
    chosen = [case for case in cases if case.case_id in members]+(list(controls) if 'control' in splits else [])
    info = dict(audit=document['audit'], extra_cases=0,
                sha256=canonical_digest(dict(plan_sha256=document['plan_sha256'],
                                             case_ids=[case.case_id for case in chosen])))
    return document, chosen, info


def select_cases(dataset_root, splits, scene_set='dataset'):
    """(plan, chosen cases, scene-set info); 'extended' adds the audited extra test scenes."""
    if is_lab_dataset(dataset_root):
        return select_lab_cases(dataset_root, splits, scene_set)
    from .p4_dataset_build import load_plan, ordered_cases
    from .p5_scenes import scene_set_cases
    plan, cases, controls = load_plan(dataset_root)
    cases, controls, info = scene_set_cases(scene_set, cases, controls)
    chosen = [case for case in ordered_cases(cases, controls) if case.split in splits]
    return plan, chosen, info


def recompute_metrics(directory, result):
    """Current-version metrics from the stored trace and verdict (no simulation)."""
    from types import SimpleNamespace

    rows = [json.loads(line) for line in (directory/TRACE_FILE).read_bytes().splitlines()]
    if result.get('observation_layout') == LAB_OBSERVATION_LAYOUT:
        from .parts import PartTable
        metrics = episode_metrics(SimpleNamespace(part=result['case']['part']), result['outcome'], rows,
                                  result['error'], PartTable.from_description(result['part_table']), lab=True)
    else:
        metrics = episode_metrics(SimpleNamespace(part=result['case']['part']), result['outcome'], rows,
                                  result['error'])
    metrics['recomputed_from_files'] = True
    return metrics


def reference_physics_identical(reference):
    """Results written before P5-B lack the key; derive it from the stored first-divergence ticks."""
    if 'physics_identical' in reference:
        return bool(reference['physics_identical'])
    first = reference['first_divergence_tick']
    return bool(reference['identical'] or (first['action'] is None and first['qpos'] is None
                                           and reference['outcome_equal']
                                           and reference['compared']['action'] == reference['reference_ticks']))


def conditions(config):
    """Scene conditions of a run; configs written before these options existed are nominal."""
    return dict(scene_set=config.get('scene_set', 'dataset'), anti_roll=bool(config.get('anti_roll', False)),
                appearance=list(config.get('appearance', [])), appearance_seed=config.get('appearance_seed'))


def build_summary(root, *, recheck=None, elapsed_wall_s=None, status=None):
    config = read_json(root/'eval_config.json')
    rows, missing = [], []
    for case_id in config['case_ids']:
        path = root/'episodes'/case_id/RESULT_FILE
        if path.is_file():
            row = read_json(path)
            row['path'] = f'episodes/{case_id}'
            current = LAB_METRICS_VERSION if row.get('observation_layout') == LAB_OBSERVATION_LAYOUT else METRICS_VERSION
            if row['metrics'].get('metrics_version') != current:
                row['metrics'] = recompute_metrics(root/'episodes'/case_id, row)
            rows.append(row)
        else:
            missing.append(case_id)
    evaluated = [row for row in rows if row['case']['split'] != 'control']
    controls = [row for row in rows if row['case']['split'] == 'control']
    # Anti-roll changes the target-floor contact on purpose, so those episodes cannot match the
    # recorded demonstration; they are counted separately instead of failing the identity check.
    # A lab scene carries its own anti-roll setting, recorded and evaluated alike, so it is always compared.
    compared_rows = [row for row in rows if row.get('reference')]
    reference_rows = [row for row in compared_rows if row.get('observation_layout') == LAB_OBSERVATION_LAYOUT
                      or not (row.get('scene_variant') or {}).get('anti_roll')]
    runs = [dict(path=row['path'], case_id=row['case']['case_id'], scene_id=row['case']['scene']['scene_id'],
                 split=row['case']['split'], family=row['case']['family'], part=row['case']['part'],
                 phrasing=row['case']['instruction']['phrasing'], instruction=dict(en=row['case']['instruction']['en'],
                                                                                   zh=row['case']['instruction'].get('zh')),
                 metrics=row['metrics'], outcome=dict(held_parts=row['outcome']['held_parts'],
                                                     contacted_parts=row['outcome']['contacted_parts'],
                                                     max_lift_m=row['outcome']['max_lift_m']),
                 error=row['error'], keyframes=row['keyframes'],
                 reference_identical=None if not row.get('reference') else row['reference']['identical'],
                 **({'category': row['case']['category']} if 'category' in row['case'] else {}))   # lab datasets
            for row in rows]
    complete = not missing
    summary = dict(schema=SUMMARY_SCHEMA, status=status or ('finalized' if complete else 'incomplete'),
                   policy=rows[0]['policy'] if rows else config['policy'], policy_spec=config['policy_spec'],
                   is_vla=bool(rows) and all(row['policy'].get('is_vla') is True for row in rows),
                   dataset=config['dataset'], plan_sha256=config['plan_sha256'], splits=config['splits'],
                   language=config['language'], horizon=config['horizon'], execute_steps=config['execute_steps'],
                   conditions=conditions(config), planned=len(config['case_ids']), finished=len(rows), missing=missing,
                   results=summarize(evaluated) if evaluated else None,
                   controls=summarize(controls)['overall'] if controls else None,
                   reference=dict(compared=len(reference_rows),
                                  identical=sum(row['reference']['identical'] for row in reference_rows),
                                  physics_identical=sum(reference_physics_identical(row['reference'])
                                                        for row in reference_rows),
                                  excluded_physics_variant=len(compared_rows)-len(reference_rows)
                                  ) if compared_rows else None,
                   recheck=recheck, elapsed_wall_s=elapsed_wall_s, runs=runs)
    summary['harness_checks'] = dict(
        all_planned_finished=complete,
        recheck_identical=None if recheck is None else all(item['identical'] for item in recheck),
        reference_identical=None if not reference_rows else summary['reference']['identical'] == len(reference_rows),
        reference_physics_identical=None if not reference_rows
        else summary['reference']['physics_identical'] == len(reference_rows))
    return summary


def compare_runs(first, second):
    """Byte comparison of two evaluation episodes (result, trace and keyframes; not timing)."""
    differing = [name for name in (RESULT_FILE, TRACE_FILE)
                 if (first/name).read_bytes() != (second/name).read_bytes()]
    frames = sorted(path.name for path in (first/'keyframes').glob('*.png')) if (first/'keyframes').is_dir() else []
    other = sorted(path.name for path in (second/'keyframes').glob('*.png')) if (second/'keyframes').is_dir() else []
    if frames != other:
        differing.append('keyframes/(file list)')
    else:
        differing += ['keyframes/'+name for name in frames
                      if (first/'keyframes'/name).read_bytes() != (second/'keyframes'/name).read_bytes()]
    return dict(case_id=first.name, identical=not differing, differing=differing[:20], keyframes_compared=len(frames))


def run_worker(root, case_ids, *, subdir='episodes', stop=lambda: False, log=print):
    import shutil
    import traceback

    from .engine import Engine

    config = read_json(root/'eval_config.json')
    dataset = Path(config['dataset'])
    scene = conditions(config)
    _, cases, _ = select_cases(dataset, set(config['splits']), scene['scene_set'])
    lookup = {case.case_id: case for case in cases}
    export_index = export_case_index(dataset) if config['reference'] else {}
    appearance = tuple(scene['appearance'])
    policy = make_policy(config['policy_spec'])
    engine = Engine()
    try:
        for case_id in case_ids:
            if stop():
                log(json.dumps(dict(event='stopped', case_id=case_id)))
                break
            directory = root/subdir/case_id
            if (directory/RESULT_FILE).is_file():
                log(json.dumps(dict(event='skip_finished', case_id=case_id)))
                continue
            if directory.exists():
                archive = root/'discarded'
                archive.mkdir(exist_ok=True)
                serial = sum(1 for _ in archive.glob(f'{subdir}-{case_id}-*'))
                shutil.move(str(directory), archive/f'{subdir}-{case_id}-{serial}')
            # Extra scenes have no recorded demonstration to compare with.
            case = lookup[case_id]
            lab = getattr(case.scene, 'obstacle_joints', None) is not None
            recorded = (dataset/'episodes'/case_id/'manifest.json').is_file()
            reference = ((LabReference if lab else Reference)(dataset, case_id, export_index)
                         if config['reference'] and recorded else None)
            try:
                result = run_eval_episode(engine, case, policy, directory, language=config['language'],
                                          horizon=config['horizon'], execute_steps=config['execute_steps'],
                                          keyframe_every=config['keyframe_every'], reference=reference,
                                          anti_roll=scene['anti_roll'], appearance=appearance,
                                          parts=case.scene.part_table if lab else PART_TABLE)
            except Exception as error:
                log(json.dumps(dict(event='episode_error', case_id=case_id, error=str(error),
                                    traceback=traceback.format_exc())))
                continue
            metrics = result['metrics']
            log(json.dumps(dict(event='episode', case_id=case_id, success=metrics['success'],
                                part_hit=metrics['part_hit'], collision=metrics['collision'],
                                reasons=metrics['failure_reasons'],
                                reference_identical=None if reference is None else result['reference']['identical'],
                                physics_identical=None if reference is None
                                else result['reference']['physics_identical'])))
    finally:
        policy.close()
        engine.close()


def config_document(policy_spec_value, policy_description, dataset_root, plan, cases, *, splits, language, horizon,
                    execute_steps, keyframe_every, reference, commit, scene_set='dataset', scene_set_sha256=None,
                    anti_roll=False, appearance=()):
    from .p5_variation import APPEARANCE_SEED
    lab = bool(cases) and getattr(cases[0].scene, 'obstacle_joints', None) is not None
    return dict(schema=CONFIG_SCHEMA, policy_spec=policy_spec_value, policy=policy_description,
                dataset=str(dataset_root), plan_sha256=plan['plan_sha256'], scene_set=scene_set,
                scene_set_sha256=scene_set_sha256, anti_roll=anti_roll, appearance=list(appearance),
                appearance_seed=APPEARANCE_SEED if appearance else None, splits=list(splits), language=language,
                horizon=horizon, execute_steps=execute_steps, keyframe_every=keyframe_every, reference=reference,
                case_ids=[case.case_id for case in cases],
                observation_layout=LAB_OBSERVATION_LAYOUT if lab else OBSERVATION_LAYOUT,
                metrics_version=LAB_METRICS_VERSION if lab else METRICS_VERSION, code_commit=commit,
                settle_reference_tick=SETTLE_TICKS - 1,
                thresholds=dict(obstacle_moved_m=OBSTACLE_MOVED_M, disturb_rotation_deg=DISTURB_ROTATION_DEG,
                                disturb_move_m=DISTURB_MOVE_M))


def describe_without_loading(spec):
    """Policy description for the config file, without starting a service connection."""
    if spec['kind'] == 'adapter':
        return dict(policy_id='adapter:'+spec['adapter'], privileged=False, is_vla=None,
                    endpoint=spec.get('endpoint') or None, image_encoding=policy_image_encoding(spec))
    return make_policy(spec).describe()

