"""Recording v2 in the installed simulator: a refused control and a usable demonstration, each replayed."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from robolab.engine import Engine
except ImportError as error:        # lightweight environments without the simulator
    raise unittest.SkipTest('needs the simulation backend') from error

from robolab.lab_dataset import plan_cases
from robolab.lab_recording import FRAMES_FILE, MANIFEST_FILE, TRACE_FILE, pad_points, run_lab_episode, verify_lab_episode
from robolab.p4_parts import PART_TABLE

CASES, CONTROLS = plan_cases('a0')


class LabRecordingSimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()
        cls.folder.cleanup()

    def record(self, case):
        manifest = run_lab_episode(self.engine, case, self.root/case.case_id)
        identical, differing = verify_lab_episode(self.engine, self.root/case.case_id, self.root/'replay'/case.case_id)
        self.assertTrue(identical, differing)
        stored = json.loads((self.root/case.case_id/MANIFEST_FILE).read_bytes())
        self.assertEqual(stored, json.loads(json.dumps(manifest)))
        frames = [json.loads(line) for line in (self.root/case.case_id/FRAMES_FILE).read_bytes().splitlines()]
        trace = [json.loads(line) for line in (self.root/case.case_id/TRACE_FILE).read_bytes().splitlines()]
        self.assertEqual(len(frames), manifest['ticks'])
        self.assertEqual(len(trace), manifest['ticks'])
        return manifest, frames, trace

    def test_blocked_control_is_recorded_as_refused(self):
        manifest, frames, trace = self.record(CONTROLS[0])
        self.assertEqual((manifest['status'], manifest['usable'], manifest['ticks']), ('refused', False, 12))
        self.assertIn('finger_obstacle', manifest['teacher']['planning_failure']['rejected'])
        self.assertTrue(all(frame['labels']['expected_contact_g'] is None for frame in frames))
        self.assertEqual({row['segment'] for row in trace}, {'settle'})

    def test_demonstration_labels_and_replay(self):
        case = next(c for c in CASES if c.role == 'planned' and c.split == 'train')
        manifest, frames, trace = self.record(case)
        self.assertEqual((manifest['status'], manifest['usable']), ('finalized', True))
        self.assertTrue(manifest['metrics']['success'])
        self.assertEqual((manifest['arm_contact_ticks'], manifest['arm_environment_ticks']), (0, 0))
        self.assertLessEqual(manifest['ticks'], 300)
        stable = manifest['stable_tick']
        aimed = manifest['aimed_part']
        actual = pad_points(trace[stable]['sample']['contacts'], PART_TABLE, {aimed}, frame='gripper')
        np.testing.assert_allclose(frames[stable]['labels']['expected_contact_g'], np.r_[actual[0], actual[1]], atol=1e-8)
        bit = 1 << PART_TABLE.part(aimed).part_id
        self.assertEqual(frames[stable]['labels']['finger_part_mask'], [bit, bit])
        for frame in frames:
            labels = frame['labels']
            self.assertEqual(labels['part'], aimed)
            self.assertEqual(labels['part_center_g'], labels['part_centers_g'][aimed])
            self.assertEqual(len(labels['expected_contact_g']), 6)
            self.assertEqual(set(frame['images']), {'agentview', 'robot0_eye_in_hand'})


if __name__ == '__main__':
    unittest.main()
