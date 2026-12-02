"""Export a collected lab dataset (v2) to per-split HDF5 training views and check them independently.

  export_lab_dataset.py --dataset outputs/lab_a0 [--out DIR]

Only the member episodes of a passed collection are exported (result.json), in index order. Normalization
statistics come from the train split alone. Every exported array is compared with the raw episode through a
second code path: the state is rebuilt from the recorded gripper pose and the base pose (not through the
exporter's reader), images are decoded with OpenCV, labels are compared with the recorded frames, and the
per-finger aggregates and part masks are recomputed from the exported raw contact arrays.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SCHEMA = 'robolab.lab_training_export.v2'


def _setup():
    os.environ.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', PYTHONDONTWRITEBYTECODE='1')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))


def aggregate_from_raw(demo, steps):
    """Second implementation of the per-finger labels and pad part masks, from the exported raw contacts."""
    import numpy as np
    from robolab.lab_export import LABEL_FORCE_N, NO_PART, SEVERAL_PARTS
    from robolab.p4_dataset_export import REGION_IDS, ROLE_IDS

    raw = {key: demo['contacts_raw/'+key][()] for key in (
        'offsets', 'finger', 'role', 'other_part', 'load_bearing', 'normal_force_N', 'position_gripper_m',
        'normal_gripper', 'region')}
    present, pad, obstacle = (np.zeros((steps, 2), bool) for _ in range(3))
    position, normal = np.full((steps, 2, 3), np.nan), np.full((steps, 2, 3), np.nan)
    force = np.zeros((steps, 2))
    part = np.full((steps, 2), NO_PART, np.int8)
    mask = np.zeros((steps, 2), np.uint8)
    target = ROLE_IDS['finger_target']
    touching = (ROLE_IDS['finger_environment'], ROLE_IDS['finger_distractor'])
    for step in range(steps):
        rows = slice(raw['offsets'][step], raw['offsets'][step+1])
        strong = raw['load_bearing'][rows] & (raw['normal_force_N'][rows] >= LABEL_FORCE_N)
        for finger in (0, 1):
            mine = strong & (raw['finger'][rows] == finger)
            obstacle[step, finger] = bool(np.any(mine & np.isin(raw['role'][rows], touching)))
            chosen = mine & (raw['role'][rows] == target)
            pads = chosen & (raw['region'][rows] == REGION_IDS['pad'])
            for part_id in set(raw['other_part'][rows][pads].tolist()):
                mask[step, finger] |= 1 << part_id
            if not chosen.any():
                continue
            weight = raw['normal_force_N'][rows][chosen]
            present[step, finger] = True
            pad[step, finger] = bool(pads.any())
            position[step, finger] = weight @ raw['position_gripper_m'][rows][chosen]/weight.sum()
            vector = weight @ raw['normal_gripper'][rows][chosen]
            normal[step, finger] = vector/np.linalg.norm(vector)
            force[step, finger] = weight.sum()
            parts = set(raw['other_part'][rows][chosen].tolist())
            part[step, finger] = parts.pop() if len(parts) == 1 else SEVERAL_PARTS
    return dict(present=present, pad=pad, position_gripper_m=position, normal_gripper=normal,
                normal_force_N=force, part=part, obstacle=obstacle, mask=mask)


def _equal(a, b):
    import numpy as np
    return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)


def verify_split(path, case_ids, root, seen_cases):
    import cv2
    import h5py
    import mujoco
    import numpy as np
    from robolab.lab_export import EXPORT_SCHEMA, SEGMENTS, demo_names
    from robolab.lab_recording import sha256_file
    from robolab.lab_scene import OBJECT_TABLE_SURFACE, ROBOT_BASE
    from robolab.p4_dataset_export import ARM_JOINTS, FINGER_JOINTS, GRIP_SITE, HAND_BODY

    report = dict(file=path.name, demos=0, steps=0, images_compared=0, max_state_position_error_m=0.,
                  max_hand_rotation_error=0., labels_compared=0)

    def fail(case_id, what, step=None):
        raise ValueError(f'{path.name} {case_id}: {what}'+('' if step is None else f' at step {step}'))

    with h5py.File(path, 'r') as handle:
        if handle.attrs['schema'] != EXPORT_SCHEMA:
            raise ValueError('Unexpected export schema')
        names = demo_names(handle)
        if len(names) != len(case_ids) or handle['data'].attrs['num_demos'] != len(case_ids):
            raise ValueError(f'{path.name}: demo count differs from the index')
        for name, case_id in zip(names, case_ids):
            demo = handle['data'][name]
            if demo.attrs['case_id'] != case_id or case_id in seen_cases:
                fail(case_id, f'unexpected or duplicate case {demo.attrs["case_id"]}')
            seen_cases.add(case_id)
            directory = root/'episodes'/case_id
            manifest = json.loads((directory/'manifest.json').read_bytes())
            trace = [json.loads(line) for line in (directory/'trace.jsonl').read_bytes().splitlines()]
            frames = [json.loads(line) for line in (directory/'frames.jsonl').read_bytes().splitlines()]
            steps = len(trace)
            case = manifest['case']
            if (demo.attrs['source_manifest_sha256'] != sha256_file(directory/'manifest.json')
                    or demo.attrs['instruction_en'] != case['instruction']['en']
                    or demo.attrs['requested_part'] != case['part'] or demo.attrs['stable_tick'] != manifest['stable_tick']
                    or demo.attrs['num_samples'] != steps):
                fail(case_id, 'demo attributes differ from the manifest')
            model = mujoco.MjModel.from_xml_path(str(directory/'model.xml'))
            data = mujoco.MjData(model)
            base, hand, site = model.body(ROBOT_BASE).id, model.body(HAND_BODY).id, model.site(GRIP_SITE).id
            fingers = [int(model.joint(joint).qposadr[0]) for joint in FINGER_JOINTS]
            arm = [int(model.joint(joint).qposadr[0]) for joint in ARM_JOINTS]
            state, joints, sim = demo['obs/state'][()], demo['obs/joint_states'][()], demo['states'][()]
            if state.shape != (steps, 8) or demo['actions'].shape != (steps, 7) or len(frames) != steps:
                fail(case_id, 'exported shapes differ')
            if not np.array_equal(demo['actions'][()], np.asarray([row['action'] for row in trace])):
                fail(case_id, 'actions differ from the applied commands')
            part_names = json.loads(demo.attrs['part_names'])
            obstacle_geoms = json.loads(demo.attrs['obstacle_geoms'])
            if (len(obstacle_geoms) != len(case['scene']['obstacles'])
                    or any(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom) < 0 for geom in obstacle_geoms)):
                fail(case_id, 'obstacle geoms do not match the scene')
            labels = {key: demo['labels/'+key][()] for key in (
                'part_center_g', 'part_centers_g', 'expected_contact_g', 'finger_part_mask', 'segment', 'correction',
                'lift_m', 'actual_part', 'nearest_surface/signed_distance_m', 'nearest_surface/point_gripper_m',
                'nearest_surface/surface')}
            for step, (row, frame) in enumerate(zip(trace, frames)):
                sample = row['sample']
                qpos = np.asarray(sample['state_at_solver']['qpos'])
                data.qpos[:] = qpos
                mujoco.mj_kinematics(model, data)
                if step == 0 and not (np.array_equal(demo['robot/T_world_base'][:3, 3], data.xpos[base])
                                      and np.array_equal(demo['robot/T_world_base'][:3, :3], data.xmat[base].reshape(3, 3))):
                    fail(case_id, 'base pose differs')
                pose = np.asarray(sample['T_world_gripper'])
                rotation = data.xmat[base].reshape(3, 3)
                expected = rotation.T @ (pose[:3, 3]-data.xpos[base])
                error = float(np.max(np.abs(state[step, :3]-expected)))
                if error > 1e-12 or not np.allclose(data.site_xpos[site], pose[:3, 3], atol=1e-12, rtol=0):
                    fail(case_id, 'base-frame position differs from the recorded gripper pose', step)
                if not np.array_equal(state[step, 6:], qpos[fingers]) or not np.array_equal(joints[step], qpos[arm]):
                    fail(case_id, 'gripper or arm joints differ', step)
                if not np.array_equal(sim[step], np.r_[qpos, sample['state_at_solver']['qvel']]):
                    fail(case_id, 'simulator state differs', step)
                vector = state[step, 3:6]
                angle = float(np.linalg.norm(vector))
                quat, matrix = np.array([1., 0, 0, 0]), np.zeros(9)
                if angle > 0:
                    mujoco.mju_axisAngle2Quat(quat, vector/angle, angle)
                mujoco.mju_quat2Mat(matrix, quat)
                hand_in_base = rotation.T @ data.xmat[hand].reshape(3, 3)
                rotation_error = float(np.max(np.abs(matrix.reshape(3, 3)-hand_in_base)))
                if rotation_error > 1e-6:
                    fail(case_id, 'axis-angle does not reproduce the hand orientation in the base frame', step)
                report['max_state_position_error_m'] = max(report['max_state_position_error_m'], error)
                report['max_hand_rotation_error'] = max(report['max_hand_rotation_error'], rotation_error)
                for camera, key, group in (('agentview', 'agentview_rgb', 'agentview'),
                                           ('robot0_eye_in_hand', 'eye_in_hand_rgb', 'eye_in_hand')):
                    record = frame['images'][camera]
                    decoded = cv2.imread(str(directory/record['file']), cv2.IMREAD_COLOR)[:, :, ::-1]
                    if not np.array_equal(demo['obs/'+key][step], decoded):
                        fail(case_id, f'{key} differs from the PNG', step)
                    if (not np.array_equal(demo[f'camera/{group}/T_world_camera'][step], record['T_world_camera'])
                            or not np.array_equal(demo[f'camera/{group}/K'][()], record['K'])):
                        fail(case_id, f'{camera} calibration differs', step)
                    report['images_compared'] += 1
                if demo['contacts_raw/offsets'][step+1]-demo['contacts_raw/offsets'][step] != len(sample['contacts']):
                    fail(case_id, 'raw contact count differs', step)
                recorded = frame['labels']
                nearest = recorded['nearest_surface']
                surface = labels['nearest_surface/surface'][step]
                checks = (
                    ('part_center_g', _equal(labels['part_center_g'][step], recorded['part_center_g'])),
                    ('part_centers_g', _equal(labels['part_centers_g'][step],
                                              [recorded['part_centers_g'][name] for name in part_names])),
                    ('expected_contact_g', _equal(labels['expected_contact_g'][step],
                                                  recorded['expected_contact_g'] or [float('nan')]*6)),
                    ('finger_part_mask', _equal(labels['finger_part_mask'][step], recorded['finger_part_mask'])),
                    ('nearest distance', _equal(labels['nearest_surface/signed_distance_m'][step],
                                                nearest['signed_distance_m'])),
                    ('nearest point', _equal(labels['nearest_surface/point_gripper_m'][step], nearest['point_gripper_m'])),
                    ('nearest surface', (surface == 0) == (nearest['geom'] == OBJECT_TABLE_SURFACE)
                     and (surface == 0 or obstacle_geoms[surface-1] == nearest['geom'])),
                    ('segment', SEGMENTS[labels['segment'][step]] == row['segment']),
                    ('correction', bool(labels['correction'][step]) == row['correction']),
                    ('lift', _equal(labels['lift_m'][step], row['observed']['lift_m'])),
                    ('actual part', (part_names[labels['actual_part'][step]] if labels['actual_part'][step] >= 0
                                     else None) == row['observed']['actual_part']),
                )
                for what, ok in checks:
                    if not ok:
                        fail(case_id, f'label {what} differs from the recording', step)
                report['labels_compared'] += len(checks)
            again = aggregate_from_raw(demo, steps)
            for key, exported in (('present', 'labels/finger_contact/present'), ('pad', 'labels/finger_contact/pad'),
                                  ('position_gripper_m', 'labels/finger_contact/position_gripper_m'),
                                  ('normal_gripper', 'labels/finger_contact/normal_gripper'),
                                  ('normal_force_N', 'labels/finger_contact/normal_force_N'),
                                  ('part', 'labels/finger_contact/part'), ('obstacle', 'labels/finger_obstacle_contact'),
                                  ('mask', 'labels/finger_part_mask')):
                if not np.allclose(again[key], demo[exported][()], atol=1e-12, rtol=0, equal_nan=True):
                    fail(case_id, f'{key} differs between the two aggregation paths')
            report['demos'] += 1
            report['steps'] += steps
    return report


def label_summary(path):
    """Per split: frames per segment, correction frames, nearest surfaces, frames with a pad on a part."""
    import h5py
    import numpy as np
    from robolab.lab_export import SEGMENTS, demo_names

    with h5py.File(path, 'r') as handle:
        demos = [handle['data'][name] for name in demo_names(handle)]
        segment = np.concatenate([demo['labels/segment'][()] for demo in demos])
        surface = np.concatenate([demo['labels/nearest_surface/surface'][()] for demo in demos])
        mask = np.concatenate([demo['labels/finger_part_mask'][()] for demo in demos])
        expected = np.concatenate([demo['labels/expected_contact_g'][()] for demo in demos])
        correction = np.concatenate([demo['labels/correction'][()] for demo in demos])
    return dict(frames=int(len(segment)), segments={SEGMENTS[k]: int((segment == k).sum()) for k in np.unique(segment)},
                correction_frames=int(correction.sum()),
                nearest_surface={('object_table' if k == 0 else f'obstacle_{k-1}'): int((surface == k).sum())
                                 for k in np.unique(surface)},
                frames_with_both_pads_on_a_part=int(np.all(mask > 0, axis=1).sum()),
                frames_without_expected_contact=int(np.isnan(expected).any(axis=1).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    _setup()
    import numpy as np
    from robolab.lab_dataset import SPLITS
    from robolab.lab_export import (ACTION_NAMES, SPLIT_FILE, STATE_FRAME, STATE_NAMES, STATS_SCHEMA,
                                    iter_policy_frames, split_stats, write_split)
    from robolab.lab_recording import publish_json, sha256_file

    root = args.dataset.resolve()
    out = (args.out or root/'export').resolve()
    index_path = root/'result.json'
    index = json.loads(index_path.read_bytes())
    if index.get('schema') != 'robolab.lab_dataset_index.v2' or not index['passed']:
        raise SystemExit('The collection did not pass its gate (result.json); refusing to export')
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    index_sha = sha256_file(index_path)
    files, reports, summaries, seen = {}, {}, {}, set()
    for split in SPLITS:
        case_ids = index['members'].get(split, [])
        if not case_ids:
            continue
        path = out/SPLIT_FILE.format(split=split)
        steps = write_split(path, split, case_ids, root, index_sha, index['plan'], index['plan_sha256'],
                            log=lambda line: None)
        reports[split] = verify_split(path, case_ids, root, seen)
        if reports[split]['steps'] != steps:
            raise ValueError('Export step count changed during verification')
        summaries[split] = label_summary(path)
        files[split] = dict(file=path.name, sha256=sha256_file(path), bytes=path.stat().st_size,
                            demos=len(case_ids), steps=steps)
        print(json.dumps(dict(event='split_exported', split=split, **files[split],
                              elapsed_s=round(time.monotonic()-started, 1))), flush=True)
    train = out/SPLIT_FILE.format(split='train')
    stats = dict(schema=STATS_SCHEMA, computed_from='train split only', file=train.name, state_frame=STATE_FRAME,
                 state_names=STATE_NAMES, action_names=ACTION_NAMES, note='numpy over exported frames; re-run the '
                 'training framework\'s own normalization step after its transforms', norm_stats=split_stats(train))
    publish_json(out/'norm_stats.json', stats)
    if split_stats(train) != stats['norm_stats']:
        raise ValueError('Normalization statistics are not reproducible')
    frame = next(iter_policy_frames(train, image_convention='libero_rotated_180'))
    canonical = next(iter_policy_frames(train))
    loader = dict(keys=sorted(frame), image_shape=list(frame['image'].shape), state_dtype=str(frame['state'].dtype),
                  actions_dtype=str(frame['actions'].dtype), task=frame['task'],
                  rotated_equals_horizontal_flip=bool(np.array_equal(frame['image'], canonical['image'][:, ::-1])))
    manifest = dict(schema=MANIFEST_SCHEMA, source_index=str(index_path), source_index_sha256=index_sha,
                    plan=index['plan'], plan_sha256=index['plan_sha256'], state_frame=STATE_FRAME, files=files,
                    verification=reports, labels=summaries, norm_stats_sha256=sha256_file(out/'norm_stats.json'),
                    loader_check=loader,
                    totals=dict(demos=sum(item['demos'] for item in files.values()),
                                steps=sum(item['steps'] for item in files.values()),
                                bytes=sum(item['bytes'] for item in files.values())),
                    lerobot_written=False, elapsed_wall_s=round(time.monotonic()-started, 3), passed=True)
    publish_json(out/'export_manifest.json', manifest)
    print(json.dumps(dict(event='finished', passed=True, totals=manifest['totals'], loader=loader)), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
