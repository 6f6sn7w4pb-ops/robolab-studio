"""Evaluation of a lab case in the installed simulator: the teacher reproduces the recording, and every
observation equals the training-view row (actions, qpos, both images, base-frame state)."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np

try:
    import h5py  # noqa: F401
    from robolab.engine import Engine
except ImportError as error:        # lightweight environments without the simulator
    raise unittest.SkipTest('needs the simulation backend') from error

from robolab.grasp_teacher import GraspTeacherPolicy
from robolab.lab_dataset import plan_cases
from robolab.lab_export import write_split
from robolab.lab_recording import run_lab_episode
from robolab.p5_eval import (LAB_HORIZON, LAB_METRICS_VERSION, LAB_OBSERVATION_LAYOUT, SETTLE_TICKS, LabReference,
                             export_case_index, make_policy, policy_spec, recompute_metrics, run_eval_episode)

ROOT = Path(__file__).resolve().parents[1]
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

    def test_only_the_executed_steps_are_held_to_the_arm_range(self):
        """End to end over HTTP with the openpi bridge (a fake model in place of openpi): an evaluation executing 5
        actions per chunk is not ended by arm values out of range in chunk steps 5-9 (the M2 smoke run of
        2026-12-03); one executing whole chunks still is (robolab-action-bounds-v3)."""
        spec = importlib.util.spec_from_file_location('serve_openpi_bridge', ROOT/'scripts'/'serve_openpi_bridge.py')
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        chunk = np.zeros((10, 7))
        chunk[:, 6] = -1.               # gripper open
        chunk[5:, 0] = 1.15             # arm dimension 0 out of range in the steps that are not executed

        class Model:
            def infer(self, inputs):
                return {'actions': chunk.copy()}

        log = io.StringIO()
        service = bridge.OpenpiBridge(Model(), config_name='pi05_robolab_lora', checkpoint='/fixture', request_log=log)
        server = bridge.make_server(service, '127.0.0.1', 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        policy = make_policy(policy_spec('adapter:pi05', f'http://127.0.0.1:{server.server_port}', 10.))
        self.addCleanup(policy.close)
        horizon = SETTLE_TICKS+3        # 15 ticks: 3 queries of 5 executed actions
        with tempfile.TemporaryDirectory() as scratch:
            runs = {name: run_eval_episode(self.engine, CASE, policy, Path(scratch)/name, horizon=horizon,
                                           execute_steps=execute_steps, keyframe_every=0, parts=CASE.scene.part_table)
                    for name, execute_steps in (('five', 5), ('whole', 0))}
        five, whole = runs['five'], runs['whole']
        self.assertIsNone(five['error'])
        self.assertEqual((five['execute_steps'], five['policy_queries'], five['metrics']['ticks']), (5, 3, horizon))
        self.assertEqual((whole['error']['kind'], whole['error']['tick']), ('policy_error', 0))
        self.assertIn('arm action outside [-1, 1] by 0.1500 at step 5, dim 0', whole['error']['message'])
        lines = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual([(line['episode_tick'], line['execute_steps'], line['checked_steps'], line['error_kind'])
                          for line in lines],
                         [(0, 5, 5, None), (5, 5, 5, None), (10, 5, 5, None), (0, None, 10, 'action_out_of_range')])
        self.assertEqual(service.stats()['unexecuted_arm_over_tolerance_responses'], 3)


if __name__ == '__main__':
    unittest.main()
