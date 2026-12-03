"""Training view v2 of a collected lab dataset: one HDF5 file per split (phase A0-4c1).

It holds the member episodes of a passed collection (result.json of scripts/build_lab_dataset.py) in index
order. The raw episodes stay the provenance record: every exported array is derived from their files, and
scripts/export_lab_dataset.py checks each one again through a second code path.

Conventions (also written into the file attributes):
- Images: 224x224 RGB uint8 with a top-left origin, as recorded (the 16:10 render resized with padding).
  openpi's LIBERO orientation (the raw robosuite frame rotated by 180 degrees) is image[:, ::-1].
- state (8): grip-site position in the robot base frame (m), axis-angle (robosuite quat2axisangle) of the hand
  body's orientation in the base frame, the two finger joints (m). The base frame keeps the state independent
  of where the arm stands (the lab arm stands 0.89 m up) and is what a real arm reports. The lab base is not
  rotated, so the orientation equals the world one, as in the P4 view.
- actions (7): the normalized OSC_POSE command applied in that 50 ms tick; gripper -1 open, +1 close.
- labels, in the gripper frame unless the name says otherwise:
  part_center_g            centre of the part the teacher aims at (model M3)
  part_centers_g           centres of all parts, by part id
  expected_contact_g       the two pads' expected contact points (model M2); NaN without a grasp-stable tick
  finger_part_mask         per finger, bit k set while the pad presses part k with >= 0.2 N
  finger_contact/*         per finger, force-weighted target contact as in the P4 view (part -2: several parts)
  finger_obstacle_contact  a finger presses the table or an obstacle
  nearest_surface/*        signed distance and nearest point of the object table plane (surface 0) or of
                           obstacle k (surface 1+k) to the grip site
  segment, correction      the teacher's segment id and whether the tick lies in a correction segment
  lift_m, actual_part, T_world_gripper
"""
import json
from pathlib import Path

import numpy as np

from .p4_dataset_export import (ARM_JOINTS, CAMERA_KEYS, FINGER_JOINTS, GRIP_SITE, HAND_BODY, IMAGE_SHAPE,
                                REGION_IDS, ROLE_IDS, _sha256, norm_stats)

EXPORT_SCHEMA = 'robolab.lab_training_view.v2'
STATS_SCHEMA = 'robolab.lab_norm_stats.v2'
SPLIT_FILE = 'lab_{split}.hdf5'
STATE_FRAME = 'robot0_base'
STATE_NAMES = ('eef_pos_x', 'eef_pos_y', 'eef_pos_z', 'eef_axis_angle_x', 'eef_axis_angle_y',
               'eef_axis_angle_z', 'gripper_qpos_finger1', 'gripper_qpos_finger2')
ACTION_NAMES = ('dx', 'dy', 'dz', 'rx', 'ry', 'rz', 'gripper')
# Every segment the recorder ('settle') and the generic teacher write; an unknown name stops the export. Ids are
# fixed: new segments go at the end ('arrival_wait', A3b: objects wait for the gripper before closing).
SEGMENTS = ('settle', 'rise', 'transit', 'approach', 'descend', 'close', 'lift', 'hold',
            'correction_deviate', 'correction_recover', 'arrival_wait')
SEGMENT_IDS = {name: index for index, name in enumerate(SEGMENTS)}
NO_PART, SEVERAL_PARTS = -1, -2
TABLE_SURFACE = 0                 # nearest_surface id: 0 the object table plane, 1+k obstacle k
LABEL_FORCE_N = .2                # the part verdict's force (p4_parts.MIN_FORCE_N)
CAMERA_GROUPS = {'agentview': 'agentview', 'robot0_eye_in_hand': 'eye_in_hand'}


def segment_id(name):
    if name not in SEGMENT_IDS:
        raise ValueError(f'unknown teacher segment {name!r}')
    return SEGMENT_IDS[name]


def geom_parts(part_table):
    """geom name -> part id, from a part table description (manifest['part_table'])."""
    return {geom: part['part_id'] for part in part_table['parts'] for geom in part['geoms']}


def surface_id(geom, obstacle_geoms):
    from .lab_scene import OBJECT_TABLE_SURFACE
    if geom == OBJECT_TABLE_SURFACE:
        return TABLE_SURFACE
    if geom in obstacle_geoms:
        return 1+list(obstacle_geoms).index(geom)
    raise ValueError(f'unknown nearest surface {geom!r}')


def finger_labels(contacts, part_of):
    """Per-finger aggregate of the load-bearing finger contacts of at least LABEL_FORCE_N (as in the P4 view).

    Position and normal are normal-force weighted means in the gripper frame; the normal is re-normalized.
    `part_of` maps target geom names to part ids. Absent contacts give NaN geometry and zero force.
    """
    present, pad, obstacle = np.zeros(2, bool), np.zeros(2, bool), np.zeros(2, bool)
    position, normal = np.full((2, 3), np.nan), np.full((2, 3), np.nan)
    force = np.zeros(2)
    part = np.full(2, NO_PART, np.int8)
    chosen = [[], []]
    for contact in contacts:
        finger = 0 if contact['finger'] == 'finger_1' else 1
        if not contact['load_bearing'] or contact['normal_force_N'] < LABEL_FORCE_N:
            continue
        if contact['pair_role'] in ('finger_environment', 'finger_distractor'):
            obstacle[finger] = True
        if contact['pair_role'] == 'finger_target':
            chosen[finger].append(contact)
    for finger, rows in enumerate(chosen):
        if not rows:
            continue
        weights = np.array([row['normal_force_N'] for row in rows])
        present[finger] = True
        pad[finger] = any(row['surface_region'] == 'pad' for row in rows)
        position[finger] = (weights[:, None]*np.array([row['position_gripper_m'] for row in rows])).sum(0)/weights.sum()
        vector = (weights[:, None]*np.array([row['normal_gripper_finger_to_other'] for row in rows])).sum(0)
        normal[finger] = vector/np.linalg.norm(vector)
        force[finger] = weights.sum()
        parts = {part_of[row['other_geom_name']] for row in rows}
        part[finger] = parts.pop() if len(parts) == 1 else SEVERAL_PARTS
    return dict(present=present, pad=pad, position_gripper_m=position, normal_gripper=normal,
                normal_force_N=force, part=part, obstacle_contact=obstacle)


def raw_contact_rows(contacts, part_of):
    """Every sampled finger contact with integer ids (other_part is -1 unless the target is touched)."""
    for contact in contacts:
        target = contact['pair_role'] == 'finger_target'
        yield dict(finger=0 if contact['finger'] == 'finger_1' else 1, role=ROLE_IDS[contact['pair_role']],
                   region=REGION_IDS[contact['surface_region']],
                   other_part=part_of[contact['other_geom_name']] if target else NO_PART,
                   load_bearing=bool(contact['load_bearing']), constraint_active=bool(contact['constraint_active']),
                   position_gripper_m=contact['position_gripper_m'],
                   normal_gripper=contact['normal_gripper_finger_to_other'],
                   force_gripper_N=contact['force_on_other_gripper_N'], normal_force_N=contact['normal_force_N'])


class BaseStateReader:
    """The 8-D state in the robot base frame, and the arm joints, from a qpos vector (MuJoCo kinematics)."""

    def __init__(self, model_xml):
        import mujoco
        from robosuite.utils.transform_utils import convert_quat, quat2axisangle

        from .lab_scene import ROBOT_BASE

        self.mujoco, self.convert_quat, self.quat2axisangle = mujoco, convert_quat, quat2axisangle
        self.model = mujoco.MjModel.from_xml_string(model_xml)
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site(GRIP_SITE).id
        self.hand = self.model.body(HAND_BODY).id
        self.base = self.model.body(ROBOT_BASE).id
        self.fingers = [int(self.model.joint(name).qposadr[0]) for name in FINGER_JOINTS]
        self.arm = [int(self.model.joint(name).qposadr[0]) for name in ARM_JOINTS]

    def __call__(self, qpos):
        mujoco, data = self.mujoco, self.data
        data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, data)
        rotation = data.xmat[self.base].reshape(3, 3)
        position = rotation.T @ (data.site_xpos[self.site]-data.xpos[self.base])
        inverse, relative = np.empty(4), np.empty(4)
        mujoco.mju_negQuat(inverse, data.xquat[self.base])
        mujoco.mju_mulQuat(relative, inverse, data.xquat[self.hand])
        axis_angle = self.quat2axisangle(self.convert_quat(relative, to='xyzw'))
        qpos = np.asarray(qpos)
        return np.r_[position, axis_angle, qpos[self.fingers]], qpos[self.arm]

    def base_pose(self):
        """T_world_base (4x4) at the last call; the base is fixed, so any call gives the same pose."""
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[self.base].reshape(3, 3)
        pose[:3, 3] = self.data.xpos[self.base]
        return pose


def read_episode(directory):
    """manifest, trace rows, frame rows and the two image stacks; each PNG must match its recorded digest."""
    from PIL import Image

    manifest = json.loads((directory/'manifest.json').read_bytes())
    trace = [json.loads(line) for line in (directory/'trace.jsonl').read_bytes().splitlines()]
    frames = [json.loads(line) for line in (directory/'frames.jsonl').read_bytes().splitlines()]
    images = {key: np.empty((len(frames),)+IMAGE_SHAPE, np.uint8) for key in CAMERA_KEYS.values()}
    for index, frame in enumerate(frames):
        for camera, key in CAMERA_KEYS.items():
            record = frame['images'][camera]
            path = directory/record['file']
            if _sha256(path) != record['sha256']:
                raise ValueError(f'{directory.name}: {record["file"]} changed since recording')
            with Image.open(path) as image:
                images[key][index] = np.asarray(image.convert('RGB'))
    return manifest, trace, frames, images


def episode_arrays(directory):
    """All exported arrays of one raw v2 episode, derived only from its files."""
    from .lab_scene import scene_from_description

    manifest, trace, frames, images = read_episode(directory)
    if manifest['schema'] != 'robolab.lab_episode.v2' or manifest['status'] != 'finalized':
        raise ValueError(f'{directory.name}: not a finalized v2 episode')
    steps = len(trace)
    if len(frames) != steps or any(frame['sample_index'] != index for index, frame in enumerate(frames)):
        raise ValueError(f'{directory.name}: frame/action count or order mismatch')
    part_of = geom_parts(manifest['part_table'])
    names = {part['name']: part['part_id'] for part in manifest['part_table']['parts']}
    ordered = [part['name'] for part in sorted(manifest['part_table']['parts'], key=lambda part: part['part_id'])]
    obstacles = scene_from_description(manifest['case']['scene']).obstacle_geoms
    reader = BaseStateReader((directory/'model.xml').read_text(encoding='utf-8'))
    out = dict(images=images)
    states, joints, labels, raw = [], [], [], []
    for row in trace:
        state, arm = reader(row['sample']['state_at_solver']['qpos'])
        states.append(state)
        joints.append(arm)
        labels.append(finger_labels(row['sample']['contacts'], part_of))
        raw.append(list(raw_contact_rows(row['sample']['contacts'], part_of)))
    out['T_world_base'] = reader.base_pose()
    out['state'] = np.asarray(states)
    out['joint_states'] = np.asarray(joints)
    out['actions'] = np.asarray([row['action'] for row in trace], dtype=np.float64)
    out['sim_states'] = np.asarray([np.r_[row['sample']['state_at_solver']['qpos'], row['sample']['state_at_solver']['qvel']]
                                    for row in trace])
    out['time_s'] = np.asarray([frame['solver_time_s'] for frame in frames])
    out['T_world_gripper'] = np.asarray([row['sample']['T_world_gripper'] for row in trace])
    for key in ('present', 'pad', 'position_gripper_m', 'normal_gripper', 'normal_force_N', 'part', 'obstacle_contact'):
        out['finger_'+key] = np.asarray([label[key] for label in labels])
    frame_labels = [frame['labels'] for frame in frames]
    out['part_center_g'] = np.asarray([label['part_center_g'] for label in frame_labels])
    out['part_centers_g'] = np.asarray([[label['part_centers_g'][name] for name in ordered] for label in frame_labels])
    out['expected_contact_g'] = np.asarray([label['expected_contact_g'] if label['expected_contact_g'] is not None
                                            else [np.nan]*6 for label in frame_labels], dtype=np.float64)
    out['finger_part_mask'] = np.asarray([label['finger_part_mask'] for label in frame_labels], np.uint8)
    out['nearest_signed_distance_m'] = np.asarray([label['nearest_surface']['signed_distance_m'] for label in frame_labels])
    out['nearest_point_gripper_m'] = np.asarray([label['nearest_surface']['point_gripper_m'] for label in frame_labels])
    out['nearest_surface'] = np.asarray([surface_id(label['nearest_surface']['geom'], obstacles)
                                         for label in frame_labels], np.int8)
    out['segment'] = np.asarray([segment_id(row['segment']) for row in trace], np.int8)
    out['correction'] = np.asarray([row['correction'] for row in trace], bool)
    out['lift_m'] = np.asarray([row['observed']['lift_m'] for row in trace])
    out['actual_part'] = np.asarray([names.get(row['observed']['actual_part'], NO_PART) for row in trace], np.int8)
    for camera in CAMERA_KEYS:
        out[f'camera_{camera}_T'] = np.asarray([frame['images'][camera]['T_world_camera'] for frame in frames])
        out[f'camera_{camera}_K'] = np.asarray(frames[0]['images'][camera]['K'])
    offsets = np.cumsum([0]+[len(items) for items in raw])
    flat = [item for items in raw for item in items]
    out['contacts_offsets'] = offsets.astype(np.int64)
    for key, dtype in (('finger', np.int8), ('role', np.int8), ('region', np.int8), ('other_part', np.int8),
                       ('load_bearing', bool), ('constraint_active', bool), ('normal_force_N', np.float64)):
        out['contacts_'+key] = np.asarray([item[key] for item in flat], dtype=dtype)
    for key in ('position_gripper_m', 'normal_gripper', 'force_gripper_N'):
        out['contacts_'+key] = np.asarray([item[key] for item in flat], dtype=np.float64).reshape(-1, 3)
    return manifest, ordered, list(obstacles), out


DEMO_LAYOUT = {
    'obs/agentview_rgb': 'images:agentview_rgb', 'obs/eye_in_hand_rgb': 'images:eye_in_hand_rgb',
    'obs/state': 'state', 'obs/joint_states': 'joint_states', 'actions': 'actions', 'states': 'sim_states',
    'time_s': 'time_s', 'robot/T_world_base': 'T_world_base', 'labels/T_world_gripper': 'T_world_gripper',
    'labels/part_center_g': 'part_center_g', 'labels/part_centers_g': 'part_centers_g',
    'labels/expected_contact_g': 'expected_contact_g', 'labels/finger_part_mask': 'finger_part_mask',
    'labels/finger_contact/present': 'finger_present', 'labels/finger_contact/pad': 'finger_pad',
    'labels/finger_contact/position_gripper_m': 'finger_position_gripper_m',
    'labels/finger_contact/normal_gripper': 'finger_normal_gripper',
    'labels/finger_contact/normal_force_N': 'finger_normal_force_N', 'labels/finger_contact/part': 'finger_part',
    'labels/finger_obstacle_contact': 'finger_obstacle_contact',
    'labels/nearest_surface/signed_distance_m': 'nearest_signed_distance_m',
    'labels/nearest_surface/point_gripper_m': 'nearest_point_gripper_m',
    'labels/nearest_surface/surface': 'nearest_surface',
    'labels/segment': 'segment', 'labels/correction': 'correction', 'labels/lift_m': 'lift_m',
    'labels/actual_part': 'actual_part',
    'camera/agentview/K': 'camera_agentview_K', 'camera/agentview/T_world_camera': 'camera_agentview_T',
    'camera/eye_in_hand/K': 'camera_robot0_eye_in_hand_K',
    'camera/eye_in_hand/T_world_camera': 'camera_robot0_eye_in_hand_T',
    'contacts_raw/offsets': 'contacts_offsets', 'contacts_raw/finger': 'contacts_finger',
    'contacts_raw/role': 'contacts_role', 'contacts_raw/region': 'contacts_region',
    'contacts_raw/other_part': 'contacts_other_part', 'contacts_raw/load_bearing': 'contacts_load_bearing',
    'contacts_raw/constraint_active': 'contacts_constraint_active',
    'contacts_raw/position_gripper_m': 'contacts_position_gripper_m',
    'contacts_raw/normal_gripper': 'contacts_normal_gripper', 'contacts_raw/force_gripper_N': 'contacts_force_gripper_N',
    'contacts_raw/normal_force_N': 'contacts_normal_force_N',
}


def _array(arrays, source):
    if source.startswith('images:'):
        return arrays['images'][source.split(':', 1)[1]]
    return arrays[source]


def file_attributes(split, index_sha256, plan, plan_sha256):
    from .p4_osc import ACTION_SPACE
    return dict(schema=EXPORT_SCHEMA, split=split, plan=plan, plan_sha256=plan_sha256,
                source_index_sha256=index_sha256, control_frequency_hz=20, image_convention='canonical_top_left_rgb',
                libero_rotated_180_equivalent='image[:, ::-1]', image_profile='d455_16x10_resize_with_pad_224',
                state_frame=STATE_FRAME, state_names=json.dumps(STATE_NAMES), action_names=json.dumps(ACTION_NAMES),
                action_space=ACTION_SPACE, segment_names=json.dumps(SEGMENTS), contact_role_ids=json.dumps(ROLE_IDS),
                contact_region_ids=json.dumps(REGION_IDS), nearest_surface_ids='0 object table plane, 1+k obstacle k',
                part_ids='per demo: attribute part_names, by part id; -1 none, -2 several parts',
                label_force_threshold_N=LABEL_FORCE_N, is_vla=False, teacher='grasp_teacher')


def demo_attributes(manifest, split, case_id, ordered, obstacles, manifest_sha256):
    case, plan = manifest['case'], manifest['teacher'].get('plan') or {}
    correction = plan.get('correction')
    return dict(num_samples=manifest['ticks'], case_id=case_id, scene_id=case['scene']['scene_id'],
                category=case['category'], family=case['family'], split=split, requested_part=case['part'],
                part_name=case['instruction']['part_name'], aimed_part=manifest['aimed_part'],
                phrasing=case['instruction']['phrasing'], template=case['instruction']['template'],
                instruction_en=case['instruction']['en'], stable_tick=manifest['stable_tick'],
                correction_planned=bool(case['correction_planned']),
                correction_applied=bool(correction and correction.get('dropped') is None),
                correction_ticks=manifest['correction_ticks'], part_names=json.dumps(ordered),
                obstacle_geoms=json.dumps(obstacles), layout_id=case['layout_id'], shape_id=case['shape_id'],
                source_path=f'episodes/{case_id}', source_manifest_sha256=manifest_sha256,
                model_xml_sha256=manifest['model_xml_sha256'], trace_sha256=manifest['trace_sha256'],
                frames_sha256=manifest['frames_sha256'], part_table=json.dumps(manifest['part_table'], sort_keys=True),
                scene=json.dumps(case['scene'], sort_keys=True), outcome=json.dumps(manifest['outcome'], sort_keys=True),
                metrics=json.dumps(manifest['metrics'], sort_keys=True))


def write_split(path, split, case_ids, root, index_sha256, plan, plan_sha256, *, log=print):
    """Write the members of one split (in the given order) to a new HDF5 file; returns the step count."""
    import h5py

    temporary = path.with_name(path.name+'.tmp')
    total = 0
    with h5py.File(temporary, 'w') as handle:
        handle.attrs.update(file_attributes(split, index_sha256, plan, plan_sha256))
        data = handle.create_group('data')
        for number, case_id in enumerate(case_ids):
            directory = root/'episodes'/case_id
            manifest, ordered, obstacles, arrays = episode_arrays(directory)
            if manifest['case']['case_id'] != case_id or manifest['case']['split'] != split or not manifest['usable']:
                raise ValueError(f'{case_id}: not a usable member of {split}')
            demo = data.create_group(f'demo_{number}')
            for target, source in DEMO_LAYOUT.items():
                value = _array(arrays, source)
                options = dict(chunks=(1,)+IMAGE_SHAPE, compression='gzip', compression_opts=4) if value.ndim == 4 else {}
                demo.create_dataset(target, data=value, **options)
            steps = len(arrays['actions'])
            demo.create_dataset('dones', data=np.r_[np.zeros(steps-1, np.uint8), 1])
            demo.attrs.update(demo_attributes(manifest, split, case_id, ordered, obstacles,
                                              _sha256(directory/'manifest.json')))
            total += steps
            log(json.dumps(dict(event='exported', split=split, demo=number, case_id=case_id, steps=steps)))
        data.attrs.update(total=total, num_demos=len(case_ids))
    temporary.replace(path)
    return total


def demo_names(handle):
    return sorted(handle['data'], key=lambda name: int(name.split('_')[1]))


def split_stats(path):
    import h5py

    with h5py.File(path, 'r') as handle:
        demos = [handle['data'][name] for name in demo_names(handle)]
        state = np.concatenate([demo['obs/state'][()] for demo in demos])
        actions = np.concatenate([demo['actions'][()] for demo in demos])
    return dict(state=norm_stats(state), actions=norm_stats(actions))


def iter_policy_frames(path, *, image_convention='canonical'):
    """Frames shaped like openpi's LIBERO LeRobot features: image, wrist_image, state, actions, task."""
    import h5py

    if image_convention not in ('canonical', 'libero_rotated_180'):
        raise ValueError('image_convention must be canonical or libero_rotated_180')
    flip = image_convention == 'libero_rotated_180'
    with h5py.File(path, 'r') as handle:
        if handle.attrs['schema'] != EXPORT_SCHEMA:
            raise ValueError('Not a lab training view v2')
        for name in demo_names(handle):
            demo = handle['data'][name]
            task = demo.attrs['instruction_en']
            agent, wrist = demo['obs/agentview_rgb'], demo['obs/eye_in_hand_rgb']
            state = demo['obs/state'][()].astype(np.float32)
            actions = demo['actions'][()].astype(np.float32)
            for step in range(len(actions)):
                image, wrist_image = agent[step], wrist[step]
                if flip:
                    image, wrist_image = image[:, ::-1], wrist_image[:, ::-1]
                yield dict(image=np.ascontiguousarray(image), wrist_image=np.ascontiguousarray(wrist_image),
                           state=state[step], actions=actions[step], task=task,
                           episode=demo.attrs['case_id'], frame_index=step)
