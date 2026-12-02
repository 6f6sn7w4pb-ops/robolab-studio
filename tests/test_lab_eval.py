"""Evaluation on lab datasets: arm-contact metric (v3), unchanged P4 metrics, summaries, case selection and
the tick-by-tick reference (NumPy only)."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from robolab.contact_store import canonical_json
from robolab.lab_collection import save_plan
from robolab.lab_sampling import LAB_SCENE_SEED
from robolab.p4_parts import PART_TABLE
from robolab.p5_eval import (LAB_METRICS_VERSION, LAB_OBSERVATION_LAYOUT, METRICS_VERSION, LabReference,
                             build_summary, episode_metrics, group_stats, is_lab_dataset, select_cases)

# The metric keys of every P4 evaluation so far (metrics v2); the lab metric must not change them.
P4_KEYS = {'any_part_contacted', 'collision', 'failure_reasons', 'finger_obstacle_frames',
           'first_finger_target_contact_tick', 'lifted', 'metrics_version', 'obstacle_max_displacement_m', 'part_hit',
           'pre_contact_target_displacement_m', 'pre_contact_target_rotation_deg', 'saturated_action_ticks', 'success',
           'target_disturbed_before_contact', 'ticks', 'time_to_success_s', 'wrong_part_contacted'}
OUTCOME = dict(contacted_parts=['thick'], held_parts=['thick'], lifted=True, finger_obstacle_frames=0,
               first_match_sample_index=40)
POSE = [0., 0., .76, 1., 0., 0., 0.]


def rows(arm=None, ticks=30, lab=True):
    out = []
    for tick in range(ticks):
        row = dict(tick=tick, action=[0.]*6+[1.], target_pose=POSE, finger_target_contacts=int(tick >= 20))
        if lab:
            row.update(obstacle_positions_m=[], arm_contacts=(arm or {}).get(tick, []))
        else:
            row['obstacle_position_m'] = [.1, .2, .76]
        out.append(row)
    return out


class MetricTests(unittest.TestCase):
    case = SimpleNamespace(part='thick')

    def test_touching_the_target_is_allowed(self):
        metrics = episode_metrics(self.case, OUTCOME, rows({25: [['gripper0_hand_collision', 'p4_stepped_bar_thick']]}),
                                  parts=PART_TABLE, lab=True)
        self.assertEqual(set(metrics), P4_KEYS | {'arm_contact_ticks', 'arm_environment_ticks', 'arm_environment_contact'})
        self.assertEqual(metrics['metrics_version'], LAB_METRICS_VERSION)
        self.assertTrue(metrics['success'])
        self.assertEqual((metrics['arm_contact_ticks'], metrics['arm_environment_ticks']), (1, 0))
        self.assertFalse(metrics['collision'] or metrics['arm_environment_contact'])

    def test_touching_a_table_is_a_collision_and_a_failure(self):
        scrape = {12: [['robot0_link7_collision', 'lab_robot_table_top']],
                  13: [['gripper0_hand_collision', 'p4_stepped_bar_thick'], ['robot0_link7_collision', 'lab_robot_table_top']]}
        metrics = episode_metrics(self.case, OUTCOME, rows(scrape), parts=PART_TABLE, lab=True)
        self.assertFalse(metrics['success'])
        self.assertTrue(metrics['collision'] and metrics['arm_environment_contact'])
        self.assertEqual((metrics['arm_contact_ticks'], metrics['arm_environment_ticks']), (2, 2))
        self.assertEqual(metrics['failure_reasons'], ['arm_environment_contact'])
        self.assertIsNone(metrics['time_to_success_s'])

    def test_p4_metrics_are_unchanged(self):
        metrics = episode_metrics(self.case, OUTCOME, rows(lab=False))
        self.assertEqual(set(metrics), P4_KEYS)
        self.assertEqual(metrics['metrics_version'], METRICS_VERSION)
        self.assertTrue(metrics['success'])

    def test_rates_add_the_arm_metric_for_lab_rows_only(self):
        lab = [dict(error=None, metrics=episode_metrics(self.case, OUTCOME, rows(), parts=PART_TABLE, lab=True))]
        p4 = [dict(error=None, metrics=episode_metrics(self.case, OUTCOME, rows(lab=False)))]
        self.assertEqual(group_stats(lab)['arm_environment_contact']['count'], 0)
        self.assertNotIn('arm_environment_contact', group_stats(p4))


class LabDatasetTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        save_plan(self.root, 'smoke', LAB_SCENE_SEED)
        plan = json.loads((self.root/'plan.json').read_bytes())
        self.test_ids = [case['case_id'] for case in plan['cases']
                         if case['split'] == 'test_instance' and case['role'] == 'planned'][:2]
        self.write_index(True)

    def tearDown(self):
        self.folder.cleanup()

    def write_index(self, passed):
        (self.root/'result.json').write_bytes(canonical_json(dict(passed=passed, members=dict(test_instance=self.test_ids))))

    def test_members_of_the_chosen_splits_then_the_controls(self):
        self.assertTrue(is_lab_dataset(self.root))
        _, cases, info = select_cases(self.root, {'test_instance', 'control'})
        self.assertEqual([case.case_id for case in cases[:2]], self.test_ids)
        self.assertEqual([case.split for case in cases[2:]], ['control']*4)
        self.assertEqual(len(select_cases(self.root, {'test_instance'})[1]), 2)
        self.assertEqual(len(info['sha256']), 64)

    def test_refusals(self):
        with self.assertRaises(ValueError):
            select_cases(self.root, {'test_instance'}, 'extended')
        self.write_index(False)
        with self.assertRaises(ValueError):
            select_cases(self.root, {'test_instance'})
        (self.root/'plan.json').write_bytes(canonical_json(dict(schema='robolab.p4_dataset_plan.v1')))
        self.assertFalse(is_lab_dataset(self.root))

    def test_summary_without_chinese_instructions(self):
        case_id = self.test_ids[0]
        metrics = episode_metrics(SimpleNamespace(part='thick'), OUTCOME, rows(), parts=PART_TABLE, lab=True)
        config = dict(case_ids=[case_id], policy={}, policy_spec=dict(kind='grasp_teacher'), dataset=str(self.root),
                      plan_sha256='p', splits=['test_instance'], language='en', horizon=300, execute_steps=0)
        (self.root/'eval_config.json').write_bytes(canonical_json(config))
        result = dict(case=dict(case_id=case_id, split='test_instance', family='box_step', part='thick',
                                scene=dict(scene_id='s'), instruction=dict(en='Grasp the thicker end of the bar.',
                                                                           phrasing='seen')),
                      policy=dict(policy_id='grasp_teacher', is_vla=False), observation_layout=LAB_OBSERVATION_LAYOUT,
                      metrics=metrics, outcome=dict(OUTCOME, max_lift_m=.15), error=None, keyframes=[],
                      # a cylinder lab scene carries its own anti-roll, recorded and evaluated alike
                      scene_variant=dict(anti_roll=True, appearance={}),
                      reference=dict(identical=True, physics_identical=True, verdict_equal=True))
        (self.root/'episodes'/case_id).mkdir(parents=True)
        (self.root/'episodes'/case_id/'result.json').write_bytes(canonical_json(result))
        summary = build_summary(self.root)
        self.assertIsNone(summary['runs'][0]['instruction']['zh'])
        self.assertEqual(summary['results']['overall']['arm_environment_contact']['count'], 0)
        self.assertEqual(summary['results']['overall']['success']['count'], 1)
        self.assertEqual(summary['reference'], dict(compared=1, identical=1, physics_identical=1,
                                                    excluded_physics_variant=0))
        self.assertTrue(summary['harness_checks']['reference_identical'])


class LabReferenceTests(unittest.TestCase):
    def test_ticks_the_recording_covers_and_the_verdict(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root/'episodes'/'c'
            directory.mkdir(parents=True)
            trace = [dict(action=[0.]*6+[float(k)], qpos_after=[float(k)]) for k in range(3)]
            (directory/'trace.jsonl').write_bytes(b''.join(canonical_json(row)+b'\n' for row in trace))
            (directory/'manifest.json').write_bytes(canonical_json(dict(outcome={}, metrics=dict(success=True))))
            for divergence in (None, 1):
                reference = LabReference(root, 'c', {})
                for tick in range(5):                      # the evaluation runs past the recording
                    action = [0.]*6+[float(tick)+(tick == divergence)]
                    reference.check(tick, {}, action, [float(tick)])
                report = reference.report({}, 5, metrics=dict(success=True))
                self.assertEqual(report['compared'], dict(action=3, qpos=3, image=0, state=0))
                self.assertEqual(report['first_divergence_tick']['action'], divergence)
                self.assertEqual(report['identical'], divergence is None)
                self.assertTrue(report['verdict_equal'])
            self.assertFalse(reference.report({}, 2, metrics=dict(success=True))['identical'])    # too short
            self.assertFalse(LabReference(root, 'c', {}).report({}, 5, metrics=dict(success=False))['verdict_equal'])


if __name__ == '__main__':
    unittest.main()
