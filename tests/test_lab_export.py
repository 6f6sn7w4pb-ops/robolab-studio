"""Training view v2: label aggregation, the second aggregation path, segment and surface ids (NumPy only)."""
import importlib.util
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from robolab.lab_export import (EXPORT_SCHEMA, LABEL_FORCE_N, NO_PART, SEGMENTS, SEVERAL_PARTS, TABLE_SURFACE,
                                finger_labels, geom_parts, iter_policy_frames, raw_contact_rows, segment_id, surface_id)
from robolab.lab_recording import finger_parts
from robolab.lab_scene import OBJECT_TABLE_SURFACE
from robolab.p4_dataset_export import ROLE_IDS
from robolab.parts import PartTable

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('export_lab_dataset', ROOT/'scripts'/'export_lab_dataset.py')
EXPORT_SCRIPT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EXPORT_SCRIPT)

# A three-part object (a mug), so nothing depends on the stepped bar's two parts.
TABLE = dict(body='mug', parts=[
    dict(name='handle', part_type='handle', geoms=['mug_handle_a', 'mug_handle_b'], part_id=0, graspable=True),
    dict(name='body', part_type='body', geoms=['mug_body'], part_id=1, graspable=True),
    dict(name='rim', part_type='rim', geoms=['mug_rim'], part_id=2, graspable=True)])
PART_OF = geom_parts(TABLE)


def contact(finger='finger_1', role='finger_target', geom='mug_body', force=1., position=(0., 0., 0.),
            normal=(1., 0., 0.), region='pad', load=True):
    other = geom if role == 'finger_target' else 'p4_obstacle_0_box'
    return dict(finger=finger, pair_role=role, other_geom_name=other, normal_force_N=force, load_bearing=load,
                constraint_active=load, surface_region=region, position_gripper_m=list(position),
                normal_gripper_finger_to_other=list(normal), force_on_other_gripper_N=[force, 0., 0.])


def raw_arrays(frames):
    """The contacts_raw/* arrays the exporter writes, for a list of per-tick contact lists."""
    rows = [list(raw_contact_rows(contacts, PART_OF)) for contacts in frames]
    flat = [item for items in rows for item in items]
    arrays = {'contacts_raw/offsets': np.cumsum([0]+[len(items) for items in rows])}
    for key, dtype in (('finger', np.int8), ('role', np.int8), ('region', np.int8), ('other_part', np.int8),
                       ('load_bearing', bool), ('normal_force_N', float)):
        arrays['contacts_raw/'+key] = np.asarray([item[key] for item in flat], dtype=dtype)
    for key in ('position_gripper_m', 'normal_gripper'):
        arrays['contacts_raw/'+key] = np.asarray([item[key] for item in flat], dtype=float).reshape(-1, 3)
    return arrays


FRAMES = [
    [],
    [contact(force=1., position=(0., 0., 0.)), contact(force=3., position=(.04, 0., 0.), normal=(0., 1., 0.)),
     contact(finger='finger_2', geom='mug_handle_b', force=2.)],
    [contact(geom='mug_handle_a'), contact(geom='mug_rim'), contact(finger='finger_2', role='finger_environment'),
     contact(finger='finger_2', geom='mug_rim', region='other_finger')],
    [contact(force=LABEL_FORCE_N/2), contact(finger='finger_2', load=False)],
]


class FingerLabelTests(unittest.TestCase):
    def test_empty_frame_has_no_fabricated_contact(self):
        label = finger_labels([], PART_OF)
        self.assertFalse(label['present'].any())
        self.assertTrue(np.isnan(label['position_gripper_m']).all())
        np.testing.assert_array_equal(label['part'], [NO_PART, NO_PART])

    def test_weights_part_ids_and_several_parts(self):
        label = finger_labels(FRAMES[1], PART_OF)
        np.testing.assert_allclose(label['position_gripper_m'][0], [.03, 0., 0.])
        np.testing.assert_allclose(label['normal_gripper'][0], np.array([1., 3., 0.])/np.sqrt(10.))
        np.testing.assert_array_equal(label['part'], [1, 0])          # body; a handle geom is part 0
        mixed = finger_labels(FRAMES[2], PART_OF)
        self.assertEqual(mixed['part'][0], SEVERAL_PARTS)
        self.assertEqual(mixed['part'][1], 2)                          # the rim, touched off the pad
        self.assertFalse(mixed['pad'][1])
        np.testing.assert_array_equal(mixed['obstacle_contact'], [False, True])
        self.assertFalse(finger_labels(FRAMES[3], PART_OF)['present'].any())

    def test_raw_rows_keep_every_contact_with_ids(self):
        rows = list(raw_contact_rows([contact(geom='mug_rim', force=.01), contact(role='finger_distractor')], PART_OF))
        self.assertEqual([row['other_part'] for row in rows], [2, NO_PART])
        self.assertEqual(rows[1]['role'], ROLE_IDS['finger_distractor'])


class SecondPathTests(unittest.TestCase):
    def test_both_aggregations_and_the_recorders_part_mask_agree(self):
        again = EXPORT_SCRIPT.aggregate_from_raw(raw_arrays(FRAMES), len(FRAMES))
        parts = PartTable.from_description(TABLE)
        for step, contacts in enumerate(FRAMES):
            first = finger_labels(contacts, PART_OF)
            for key, other in (('present', 'present'), ('pad', 'pad'), ('position_gripper_m', 'position_gripper_m'),
                               ('normal_gripper', 'normal_gripper'), ('normal_force_N', 'normal_force_N'),
                               ('part', 'part'), ('obstacle_contact', 'obstacle')):
                np.testing.assert_allclose(np.asarray(again[other][step], float), np.asarray(first[key], float),
                                           atol=1e-12, rtol=0, err_msg=key)
            np.testing.assert_array_equal(again['mask'][step], finger_parts(contacts, parts)[1])
        np.testing.assert_array_equal(again['mask'][2], [0b101, 0])    # handle and rim pads; finger 2 is off-pad


class IdTests(unittest.TestCase):
    def test_segments_cover_every_teacher_move(self):
        source = (ROOT/'robolab'/'grasp_teacher.py').read_text(encoding='utf-8')
        moves = set(re.findall(r"Move\('([a-z_]+)'", source)) | {'settle'}
        logged = set(re.findall(r"log\.append\(\('([a-z_]+)'", source))     # ticks logged outside a move
        self.assertIn('arrival_wait', logged)
        self.assertEqual(moves | logged, set(SEGMENTS))
        self.assertEqual(SEGMENTS[:10], ('settle', 'rise', 'transit', 'approach', 'descend', 'close', 'lift', 'hold',
                                         'correction_deviate', 'correction_recover'))     # ids of earlier exports
        self.assertEqual(segment_id('settle'), 0)
        with self.assertRaises(ValueError):
            segment_id('wave')

    def test_surfaces(self):
        obstacles = ('p4_obstacle_0_box', 'p4_obstacle_1_box')
        self.assertEqual(surface_id(OBJECT_TABLE_SURFACE, obstacles), TABLE_SURFACE)
        self.assertEqual(surface_id('p4_obstacle_1_box', obstacles), 2)
        with self.assertRaises(ValueError):
            surface_id('floor', obstacles)


@unittest.skipUnless(importlib.util.find_spec('h5py'), 'h5py is not installed')
class LoaderTests(unittest.TestCase):
    def test_policy_frames_and_image_conventions(self):
        import h5py
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'view.hdf5'
            image = np.zeros((2, 224, 224, 3), np.uint8)
            image[:, :, 0] = 255           # left column red in canonical orientation
            with h5py.File(path, 'w') as handle:
                handle.attrs['schema'] = EXPORT_SCHEMA
                demo = handle.create_group('data/demo_0')
                demo['obs/agentview_rgb'] = image
                demo['obs/eye_in_hand_rgb'] = image
                demo['obs/state'] = np.ones((2, 8))
                demo['actions'] = np.full((2, 7), .5)
                demo.attrs.update(case_id='c', instruction_en='Grasp the handle of the mug and lift it.')
            canonical = list(iter_policy_frames(path))
            rotated = list(iter_policy_frames(path, image_convention='libero_rotated_180'))
            self.assertEqual(len(canonical), 2)
            self.assertEqual(canonical[0]['state'].dtype, np.float32)
            self.assertEqual(canonical[0]['image'][0, 0, 0], 255)
            self.assertEqual(rotated[0]['image'][0, -1, 0], 255)
            self.assertEqual(rotated[1]['task'], 'Grasp the handle of the mug and lift it.')
            with h5py.File(path, 'r+') as handle:
                handle.attrs['schema'] = 'robolab.p4_training_view.v1'
            with self.assertRaises(ValueError):
                next(iter_policy_frames(path))


if __name__ == '__main__':
    unittest.main()
