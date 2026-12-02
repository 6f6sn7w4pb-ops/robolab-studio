"""Training view v2 in the installed simulator: export one recorded episode, check it, catch tampering."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

try:
    import h5py
    from robolab.engine import Engine
except ImportError as error:        # lightweight environments without the simulator
    raise unittest.SkipTest('needs the simulation backend') from error

from robolab.lab_dataset import plan_cases
from robolab.lab_export import BaseStateReader, write_split
from robolab.lab_recording import run_lab_episode
from robolab.lab_scene import LAB_BASE_XY
from robolab.p4_dataset_export import StateReader

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('export_lab_dataset', ROOT/'scripts'/'export_lab_dataset.py')
EXPORT_SCRIPT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EXPORT_SCRIPT)
CASES, CONTROLS = plan_cases('smoke')
# The first planned case with a correction segment and an obstacle, so those labels are exercised.
CASE = next(case for case in CASES if case.role == 'planned' and case.correction_planned and case.scene.obstacles)


class LabExportSimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        run_lab_episode(cls.engine, CASE, cls.root/'episodes'/CASE.case_id)
        cls.path = cls.root/f'lab_{CASE.split}.hdf5'
        cls.steps = write_split(cls.path, CASE.split, [CASE.case_id], cls.root, 'index-digest', 'smoke', 'plan-digest',
                                log=lambda line: None)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()
        cls.folder.cleanup()

    def check(self, path):
        return EXPORT_SCRIPT.verify_split(path, [CASE.case_id], self.root, set())

    def test_export_passes_the_independent_check(self):
        report = self.check(self.path)
        self.assertEqual((report['demos'], report['steps'], report['images_compared']), (1, self.steps, 2*self.steps))
        self.assertLess(report['max_hand_rotation_error'], 1e-12)
        summary = EXPORT_SCRIPT.label_summary(self.path)
        self.assertGreater(summary['correction_frames'], 0)
        self.assertIn('obstacle_0', summary['nearest_surface'])
        self.assertEqual(summary['frames_without_expected_contact'], 0)

    def test_state_is_the_world_state_moved_to_the_base(self):
        xml = (self.root/'episodes'/CASE.case_id/'model.xml').read_text(encoding='utf-8')
        base, world = BaseStateReader(xml), StateReader(xml)
        with h5py.File(self.path, 'r') as handle:
            demo = handle['data/demo_0']
            sim, state = demo['states'][()], demo['obs/state'][()]
            nq = base.model.nq
            for step in (0, len(sim)//2, len(sim)-1):
                ours, _ = base(sim[step, :nq])
                theirs, _, _, _ = world(sim[step, :nq])
                np.testing.assert_array_equal(ours, state[step])
                base_position = [LAB_BASE_XY[0], LAB_BASE_XY[1], CASE.scene.layout.robot_table_height]
                np.testing.assert_array_equal(ours[:3], theirs[:3]-base_position)
                np.testing.assert_array_equal(ours[3:], theirs[3:])       # the lab base is not rotated

    def test_tampering_is_detected(self):
        for dataset, index, what in (('obs/state', (3, 2), 'base-frame position'),
                                     ('labels/finger_part_mask', (-1, 0), 'finger_part_mask'),
                                     ('actions', (5, 1), 'actions differ')):
            with self.subTest(dataset=dataset):
                copy = self.root/'tampered.hdf5'
                shutil.copyfile(self.path, copy)
                with h5py.File(copy, 'r+') as handle:
                    values = handle['data/demo_0/'+dataset]
                    values[index] = values[index]+(1 if values.dtype == np.uint8 else 1e-9)
                with self.assertRaisesRegex(ValueError, what):
                    self.check(copy)

    def test_a_refused_episode_is_not_exported(self):
        control = CONTROLS[0]
        run_lab_episode(self.engine, control, self.root/'episodes'/control.case_id)
        with self.assertRaisesRegex(ValueError, 'not a finalized'):
            write_split(self.root/'refused.hdf5', 'control', [control.case_id], self.root, 'i', 'smoke', 'p',
                        log=lambda line: None)


if __name__ == '__main__':
    unittest.main()
