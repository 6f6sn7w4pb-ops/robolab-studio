"""Recording v2: one episode of a lab dataset case, with the new labels (phase A0-4b).

An episode runs the generic rule teacher (or a replay of recorded actions) in the case's lab scene through
the evaluation's scene loader, OSC controller and part verdict, and stops when the teacher's plan ends
(at most 300 ticks). Images and labels come from the solver input state of each tick's contact sample,
the same moment the contacts and the action belong to (as in the first datasets).

Files in an episode folder:
- manifest.json   case, part table, teacher plan, versions, outcome, metrics and file digests
- model.xml       the compiled scene
- trace.jsonl     per tick: teacher segment and correction flag, applied normalized OSC action, finger contact
                  sample, arm and hand contacts with anything outside the robot, object poses after the tick
- frames.jsonl    per tick: both padded 224 x 224 images with calibration, and labels:
                  part_center_g      centre of the part the teacher aims at, gripper frame (model M3)
                  expected_contact_g the two pads' contact points at the grasp-stable tick, in the current
                                     gripper frame; after that tick the current contacts (model M2)
                  finger_parts, finger_part_mask  parts each pad presses (>= 0.2 N), bitmask by part id
                  nearest_surface    nearest of the table plane and the obstacles to the grip site
- rgb/            PNG images

The grasp-stable tick is the first tick from which both pads press only the same part of the requested
type for 0.2 s (the part verdict's contact rule). An episode is usable for training when the teacher did not
refuse, it succeeded, a grasp-stable tick exists, and the arm and hand never touched anything but the target
(a scrape of a table or an obstacle drops it).
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .contact_store import canonical_json

SCHEMA = 'robolab.lab_episode.v2'
MANIFEST_FILE = 'manifest.json'
MODEL_FILE = 'model.xml'
TRACE_FILE = 'trace.jsonl'
FRAMES_FILE = 'frames.jsonl'
CAMERAS = ('agentview', 'robot0_eye_in_hand')
COMPARED = (TRACE_FILE, FRAMES_FILE)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def publish_json(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_bytes(canonical_json(value)+b'\n')
    temporary.replace(path)


def _rows(contacts, finger, parts, names=None):
    from .p4_parts import MIN_FORCE_N
    return [c for c in contacts if c['finger'] == finger and c['pair_role'] == 'finger_target'
            and c['surface_region'] == 'pad' and c['load_bearing'] and c['normal_force_N'] >= MIN_FORCE_N
            and (names is None or parts.part_of_geom(c['other_geom_name']) in names)]


def finger_parts(contacts, parts):
    """Parts each pad presses with a load-bearing contact of at least the verdict's force, and bitmasks."""
    pressed = {finger: sorted({parts.part_of_geom(c['other_geom_name']) for c in _rows(contacts, finger, parts)})
               for finger in ('finger_1', 'finger_2')}
    ids = {part.name: part.part_id for part in parts.parts}
    return pressed, [sum(1 << ids[name] for name in pressed[finger]) for finger in ('finger_1', 'finger_2')]


def pad_points(contacts, parts, names, frame='world'):
    """Force-weighted pad contact point of each finger on the given parts, or None per finger."""
    key = 'position_world_m' if frame == 'world' else 'position_gripper_m'
    points = []
    for finger in ('finger_1', 'finger_2'):
        rows = _rows(contacts, finger, parts, names)
        if not rows:
            points.append(None)
            continue
        weights = np.array([c['normal_force_N'] for c in rows])
        points.append((weights[:, None]*np.array([c[key] for c in rows])).sum(0)/weights.sum())
    return points


def stable_tick(pressed_by_tick, parts, part_type, span):
    """First tick from which both pads press only one same part of `part_type` for `span` more ticks."""
    def held(pressed):
        first, second = pressed['finger_1'], pressed['finger_2']
        return len(first) == 1 and first == second and parts.answers(first[0], part_type)
    for tick in range(len(pressed_by_tick)-span):
        window = pressed_by_tick[tick:tick+span+1]
        if all(held(p) for p in window) and len({p['finger_1'][0] for p in window}) == 1:
            return tick
    return None


def expected_contacts(samples, pressed_by_tick, parts, part_type, span):
    """(stable tick, per-tick 6 numbers or None): the M2 supervision target."""
    from .contact_geometry import point_to_local

    tick = stable_tick(pressed_by_tick, parts, part_type, span)
    if tick is None:
        return None, [None]*len(samples)
    grasped = {pressed_by_tick[tick]['finger_1'][0]}
    world = pad_points(samples[tick]['contacts'], parts, grasped)
    labels, last = [], None
    for index, sample in enumerate(samples):
        transform = np.asarray(sample['T_world_gripper'])
        if index < tick:
            points = [point_to_local(transform, point) for point in world]
        else:
            current = pad_points(sample['contacts'], parts, grasped, frame='gripper')
            points = [now if now is not None else before for now, before in zip(current, last or [None, None])]
            if any(point is None for point in points):
                points = [point_to_local(transform, w) if p is None else p for p, w in zip(points, world)]
            last = points
        labels.append([round(float(v), 9) for point in points for v in point])
    return tick, labels


def robot_environment_contacts(model, data, robot_geoms, finger_geoms):
    """Contacts of the arm and hand (not the fingers) with anything outside the robot."""
    found = set()
    for index in range(data.ncon):
        contact = data.contact[index]
        pair = (int(contact.geom1), int(contact.geom2))
        own = [geom for geom in pair if geom in robot_geoms]
        if len(own) != 1 or own[0] in finger_geoms:
            continue
        other = pair[1] if own[0] == pair[0] else pair[0]
        found.add((model.geom(own[0]).name, model.geom(other).name))
    return sorted(list(pair) for pair in found)


def nearest_surface(model, data, scene, transform):
    """Nearest of the table plane and the obstacle boxes to the grip site (signed distance, gripper frame)."""
    from .contact_geometry import point_to_local
    from .lab_scene import OBJECT_TABLE_SURFACE
    from .p4_pilot_labels import box_surface

    point = np.asarray(transform)[:3, 3]
    table = model.geom(OBJECT_TABLE_SURFACE).id
    height = float(point[2]-data.geom_xpos[table][2])
    candidates = [(OBJECT_TABLE_SURFACE, np.r_[point[:2], data.geom_xpos[table][2]], height)]
    for name in scene.obstacle_geoms:
        geom = model.geom(name).id
        surface, signed = box_surface(point, data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3),
                                      model.geom_size[geom])
        candidates.append((name, surface, signed))
    name, surface, signed = min(candidates, key=lambda item: abs(item[2]))
    return dict(geom=name, signed_distance_m=round(float(signed), 9),
                point_gripper_m=[round(float(v), 9) for v in point_to_local(transform, surface)])


class ReplayPolicy:
    """Recorded actions and teacher segments, for the byte-for-byte check of an episode."""
    policy_id = 'replay'
    privileged = False
    is_vla = False

    def __init__(self, rows):
        self.rows = rows
        self.log = []

    def describe(self):
        return dict(policy_id='replay', privileged=False, is_vla=False, ticks=len(self.rows))

    def reset(self, context):
        self.log = []
        self.index = 0

    def act(self, observation):
        if self.index >= len(self.rows):
            return [[0.]*7]
        row = self.rows[self.index]
        self.index += 1
        self.log.append((row['segment'], row['correction']))
        return [row['action']]

    def close(self):
        pass


def run_lab_episode(engine, case, directory, *, policy=None, max_ticks=None, aimed_part=None):
    """Record one case; returns the manifest. The teacher's refusal is a recorded outcome (status 'refused').
    `aimed_part` names the part a replay aims at (a teacher reports its own after planning)."""
    import mujoco

    from .contact_overlay import restore_solver_pose
    from .grasp_teacher import MAX_TICKS, GraspTeacherPolicy
    from .p3_contact import geoms_below
    from .p4_osc import ACTION_SPACE, OSC_PERIOD_S
    from .p4_parts import REQUIRED_CONTACT_S, PartEvidence
    from .p5_eval import EpisodeContext, episode_metrics
    from .p5_variation import load_eval_scene

    max_ticks = max_ticks or MAX_TICKS
    policy = policy or GraspTeacherPolicy()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'rgb').mkdir()
    scene = case.scene
    parts = scene.part_table
    osc, variant = load_eval_scene(engine, scene)
    model = engine.model
    parts.check_model(model)
    (directory/MODEL_FILE).write_text(engine.base_xml, encoding='utf-8')
    target = int(model.joint(parts.body+'_joint').qposadr[0])
    obstacles = [int(model.joint(name).qposadr[0]) for name in scene.obstacle_joints]
    robot_geoms = geoms_below(model, model.body('robot0_base').id)
    finger_geoms = set().union(*(geoms_below(model, int(model.jnt_bodyid[j])) for j in engine.robot.gids))
    evidence = PartEvidence(case.part, float(engine.data.qpos[target+2]), sample_period_s=OSC_PERIOD_S, parts=parts)
    manifest = dict(schema=SCHEMA, status='recording', case=case.describe(), part_table=parts.describe(),
                    scene_variant=variant, model_xml_sha256=sha256_file(directory/MODEL_FILE),
                    versions=dict(mujoco=mujoco.__version__, robosuite='1.4.1'), action_space=ACTION_SPACE,
                    control_period_s=OSC_PERIOD_S, physics_dt_s=float(model.opt.timestep),
                    physics_substeps=osc.substeps, initial_qpos_sha256=hashlib.sha256(
                        canonical_json(engine.data.qpos.tolist())).hexdigest())
    publish_json(directory/MANIFEST_FILE, manifest)
    policy.reset(EpisodeContext(engine, osc, case, case.instruction_en, 'en', parts))
    shadow = mujoco.MjData(model)
    samples, frames, rows, pressed_by_tick = [], [], [], []
    arm_ticks = environment_ticks = 0
    target_names = {geom for part in parts.parts for geom in part.geoms}
    try:
        with (directory/TRACE_FILE).open('xb') as trace:
            for tick in range(max_ticks):
                chunk = policy.act(None)
                if len(policy.log) == tick:                       # the teacher's plan has ended
                    break
                segment, correction = policy.log[tick]
                action = [float(v) for v in chunk[0]]
                sample = osc.step(action)
                observed = evidence.observe(sample, sample['state_at_solver']['qpos'][target+2])
                qpos = engine.data.qpos
                arm = robot_environment_contacts(model, engine.data, robot_geoms, finger_geoms)
                row = dict(index=tick, segment=segment, correction=bool(correction), action=action, sample=sample,
                           observed=observed, arm_contacts=arm, target_pose=qpos[target:target+7].tolist(),
                           obstacle_positions_m=[qpos[a:a+3].tolist() for a in obstacles],
                           qpos_after=qpos.tolist(), qvel_after=engine.data.qvel.tolist())
                trace.write(canonical_json(row)+b'\n')
                arm_ticks += bool(arm)
                environment_ticks += any(other not in target_names for _, other in arm)
                frames.append(_capture(engine, shadow, sample, scene, parts, directory, segment, correction,
                                       restore_solver_pose))
                pressed, _ = finger_parts(sample['contacts'], parts)
                pressed_by_tick.append(pressed)
                samples.append(sample)
                rows.append(dict(tick=tick, action=action, target_pose=row['target_pose'],
                                 obstacle_positions_m=row['obstacle_positions_m'],
                                 finger_target_contacts=sum(c['pair_role'] == 'finger_target' and c['load_bearing']
                                                            for c in sample['contacts'])))
    except Exception as error:
        manifest.update(status='capture_error', error=str(error)[:500], ticks=len(rows))
        publish_json(directory/MANIFEST_FILE, manifest)
        raise
    plan = getattr(policy, 'plan', None)
    aimed = plan.candidate.part if plan is not None else aimed_part or parts.aim_for(case.part)
    span = int(round(REQUIRED_CONTACT_S/OSC_PERIOD_S))
    stable, expected = expected_contacts(samples, pressed_by_tick, parts, case.part, span)
    with (directory/FRAMES_FILE).open('xb') as stream:
        for frame, label in zip(frames, expected):
            frame['labels'].update(part=aimed, part_center_g=frame['labels']['part_centers_g'][aimed],
                                   expected_contact_g=label)
            stream.write(canonical_json(frame)+b'\n')
    outcome = evidence.result()
    metrics = episode_metrics(case, outcome, rows, None, parts)
    teacher = policy.describe()
    refused = 'planning_failure' in teacher
    manifest.update(status='refused' if refused else 'finalized', ticks=len(rows), teacher=teacher,
                    aimed_part=aimed, outcome=outcome, metrics=metrics, stable_tick=stable,
                    arm_contact_ticks=arm_ticks, arm_environment_ticks=environment_ticks,
                    correction_ticks=sum(1 for _, flag in policy.log if flag),
                    trace_sha256=sha256_file(directory/TRACE_FILE), frames_sha256=sha256_file(directory/FRAMES_FILE),
                    usable=bool(not refused and metrics['success'] and stable is not None and not environment_ticks))
    publish_json(directory/MANIFEST_FILE, manifest)
    return manifest


def _capture(engine, shadow, sample, scene, parts, directory, segment, correction, restore_solver_pose):
    from PIL import Image

    from .contact_geometry import point_to_local

    restore_solver_pose(engine.model, shadow, sample)
    transform = np.asarray(sample['T_world_gripper'])
    site = engine.robot.site
    if (not np.allclose(shadow.site_xpos[site], transform[:3, 3], atol=1e-9, rtol=0)
            or not np.allclose(shadow.site_xmat[site].reshape(3, 3), transform[:3, :3], atol=1e-9, rtol=0)):
        raise ValueError('solver gripper pose mismatch')
    calibration = engine.camera_calibration(shadow)
    stored = {camera['name']: camera for camera in sample['camera_calibration']}
    rgb = engine.camera_rgb(shadow)
    index = sample['sample_index']
    images = {}
    for camera in CAMERAS:
        for field in ('K', 'T_world_camera'):
            if not np.allclose(calibration[camera][field], stored[camera][field], atol=1e-9, rtol=0):
                raise ValueError('solver camera calibration mismatch')
        relative = Path('rgb')/f'{index:06d}_{camera}.png'
        Image.fromarray(rgb[camera]).save(directory/relative)
        images[camera] = dict(file=relative.as_posix(), sha256=sha256_file(directory/relative),
                              K=stored[camera]['K'], T_world_camera=stored[camera]['T_world_camera'],
                              image_profile=stored[camera].get('image_profile'), width=224, height=224)
    pressed, masks = finger_parts(sample['contacts'], parts)
    centres = {name: [round(float(v), 9) for v in point_to_local(transform, parts.center_world(engine.model, shadow, name))]
               for name in parts.names}
    labels = dict(part_centers_g=centres, finger_parts=pressed, finger_part_mask=masks,
                  nearest_surface=nearest_surface(engine.model, shadow, scene, transform),
                  segment=segment, correction=bool(correction))
    return dict(sample_index=index, solver_time_s=sample['solver_step_start_time_s'], images=images, labels=labels)


def verify_lab_episode(engine, directory, scratch):
    """Replay the recorded actions in a fresh scene into `scratch`; True when trace, frames and every image
    match byte for byte. Returns (identical, differing file names)."""
    from .lab_dataset import LabCase
    from .lab_scene import scene_from_description

    directory, scratch = Path(directory), Path(scratch)
    manifest = json.loads((directory/MANIFEST_FILE).read_bytes())
    described = manifest['case']
    scene = scene_from_description(described['scene'])
    instruction = described['instruction']
    case = LabCase(described['case_id'], scene, described['category'], described['part'], instruction['en'],
                   instruction['phrasing'], instruction['template'], instruction['part_name'], described['role'],
                   described['expected'], described['correction_planned'])
    if canonical_json(case.describe()) != canonical_json(described):
        raise ValueError('case does not round-trip from the manifest')
    rows = [json.loads(line) for line in (directory/TRACE_FILE).read_bytes().splitlines()]
    if scratch.exists():
        shutil.rmtree(scratch)
    run_lab_episode(engine, case, scratch, policy=ReplayPolicy(rows), max_ticks=len(rows)+1,
                    aimed_part=manifest['aimed_part'])
    differing = [name for name in COMPARED if sha256_file(directory/name) != sha256_file(scratch/name)]
    images = sorted(path.name for path in (directory/'rgb').iterdir())
    if images != sorted(path.name for path in (scratch/'rgb').iterdir()):
        differing.append('rgb/(file list)')
    else:
        differing += ['rgb/'+name for name in images if sha256_file(directory/'rgb'/name) != sha256_file(scratch/'rgb'/name)]
    return not differing, differing
