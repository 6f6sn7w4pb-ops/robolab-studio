"""Evaluation of a lab case in the installed simulator: the teacher reproduces the recording, and every
observation equals the training-view row (actions, qpos, both images, base-frame state)."""
import json
from pathlib import Path
import tempfile
import unittest

try:
    import h5py  # noqa: F401
    from robolab.engine import Engine
except ImportError as error:        # lightweight environments without the simulator
    raise unittest.SkipTest('needs the simulation backend') from error

from robolab.grasp_teacher import GraspTeacherPolicy
from robolab.lab_dataset import plan_cases
from robolab.lab_export import write_split
from robolab.lab_recording import run_lab_episode
from robolab.p5_eval import (LAB_HORIZON, LAB_METRICS_VERSION, LAB_OBSERVATION_LAYOUT, LabReference,
                             export_case_index, recompute_metrics, run_eval_episode)

CASES, _ = plan_cases('smoke')
# A test case with an obstacle and a correction segment (usable in the smoke collection).
CASE = next(case for case in CASES if case.role == 'planned' and case.split == 'test_instance'
            and case.correction_planned and case.scene.obstacles)


class LabEvalSimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        recorded = run_lab_episode(cls.engine, CASE, cls.root/'episodes'/CASE.case_id)
        cls.recorded_ticks = recorded['ticks']
        (cls.root/'export').mkdir()
        write_split(cls.root/'export'/f'lab_{CASE.split}.hdf5', CASE.split, [CASE.case_id], cls.root, 'i', 'smoke',
                    'p', log=lambda line: None)
        reference = LabReference(cls.root, CASE.case_id, export_case_index(cls.root))
        cls.directory = cls.root/'eval'/CASE.case_id
        cls.result = run_eval_episode(cls.engine, CASE, GraspTeacherPolicy(), cls.directory, reference=reference,
                                      keyframe_every=0, parts=CASE.scene.part_table)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()
        cls.folder.cleanup()

    def test_the_evaluation_reproduces_the_recording_and_the_training_view(self):
        reference = self.result['reference']
        ticks = self.recorded_ticks
        self.assertEqual(reference['compared'], dict(action=ticks, qpos=ticks, image=ticks, state=ticks))
        self.assertTrue(reference['identical'] and reference['exported_view_compared'], reference)

    def test_lab_result_layout_and_metrics(self):
        result, metrics = self.result, self.result['metrics']
        self.assertEqual(result['observation_layout'], LAB_OBSERVATION_LAYOUT)
        self.assertEqual(result['horizon'], LAB_HORIZON)
        self.assertEqual(result['part_table'], CASE.scene.part_table.describe())
        self.assertEqual(metrics['metrics_version'], LAB_METRICS_VERSION)
        self.assertTrue(metrics['success'])
        self.assertEqual(metrics['ticks'], LAB_HORIZON)
        self.assertEqual(metrics['arm_environment_ticks'], 0)
        rows = [json.loads(line) for line in (self.directory/'trace.jsonl').read_bytes().splitlines()]
        self.assertTrue(all('arm_contacts' in row for row in rows))
        again = recompute_metrics(self.directory, json.loads((self.directory/'result.json').read_bytes()))
        self.assertEqual({key: value for key, value in again.items() if key != 'recomputed_from_files'}, metrics)


if __name__ == '__main__':
    unittest.main()
