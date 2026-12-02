"""Lab dataset collection rules: rounds, reserve replacement, pairs and shortfalls (no simulator)."""
from pathlib import Path
import tempfile
import unittest

from robolab.lab_collection import CHECK_FILE, build_index, groups, load_plan, members, pending_scenes, save_plan
from robolab.lab_recording import MANIFEST_FILE, publish_json
from robolab.lab_sampling import LAB_SCENE_SEED


class CollectionRuleTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        save_plan(self.root, 'smoke', LAB_SCENE_SEED)
        _, self.cases, self.controls = load_plan(self.root)
        self.ordered, self.planned = groups(self.cases)
        self.key = 'stepped_bar/box_step/train'

    def tearDown(self):
        self.folder.cleanup()

    def mark(self, cases, usable=True, status='verified'):
        for case in cases:
            directory = self.root/'episodes'/case.case_id
            directory.mkdir(parents=True, exist_ok=True)
            publish_json(directory/CHECK_FILE, dict(case_id=case.case_id, status=status, usable=usable))

    def outcome(self, cases, status='finalized', success=True, teacher=None, saturated=0, arm=0):
        """A minimal episode manifest with the fields the index reads."""
        for case in cases:
            publish_json(self.root/'episodes'/case.case_id/MANIFEST_FILE, dict(
                status=status, ticks=200, stable_tick=120 if success else None, correction_ticks=0,
                teacher=teacher or dict(plan=dict(correction=None)), arm_contact_ticks=arm, arm_environment_ticks=0,
                metrics=dict(success=success, failure_reasons=[] if success else ['not_lifted'],
                             saturated_action_ticks=saturated)))

    def scenes(self, key):
        return self.ordered[key]

    def test_first_round_records_the_planned_scenes_and_the_controls(self):
        pending, shortfall = pending_scenes(self.root, self.cases, self.controls)
        planned = [case.scene.scene_id for case in self.cases if case.role == 'planned']
        expected = list(dict.fromkeys(planned))+[control.scene.scene_id for control in self.controls]
        self.assertEqual(sorted(pending), sorted(expected))
        self.assertEqual(shortfall, {})
        self.assertEqual(self.planned[self.key], 2)
        self.assertEqual(len(self.scenes(self.key)), 5)               # two planned, three reserves (the minimum)

    def test_an_unusable_scene_is_replaced_by_the_next_reserve_and_pairs_stay_whole(self):
        planned = [case for case in self.cases if case.role == 'planned']
        first_id, first_cases = self.scenes(self.key)[0]
        self.mark([case for case in planned if case not in first_cases])
        self.mark(first_cases[:1])
        self.mark(first_cases[1:], usable=False)                     # one half of the pair fails
        self.mark(self.controls, usable=False)
        pending, shortfall = pending_scenes(self.root, self.cases, self.controls)
        reserve_id, reserve_cases = self.scenes(self.key)[2]
        self.assertEqual(pending, [reserve_id])
        self.mark(reserve_cases)
        chosen, replaced, _ = members(self.root, self.cases)
        accepted = {case.scene.scene_id for case in chosen[self.key]}
        self.assertEqual(accepted, {self.scenes(self.key)[1][0], reserve_id})
        self.assertEqual(replaced[self.key], [first_id])
        self.assertEqual(pending_scenes(self.root, self.cases, self.controls), ([], {}))

    def test_running_out_of_reserves_is_a_shortfall(self):
        planned = [case for case in self.cases if case.role == 'planned']
        first_cases = self.scenes(self.key)[0][1]
        self.mark([case for case in planned if case not in first_cases])
        self.mark(first_cases, status='mismatch', usable=False)       # a replay mismatch is unusable too
        for _, reserve_cases in self.scenes(self.key)[2:]:
            self.mark(reserve_cases, usable=False)
        self.mark(self.controls, usable=False)
        pending, shortfall = pending_scenes(self.root, self.cases, self.controls)
        self.assertEqual(pending, [])
        self.assertEqual(shortfall, {self.key: 1})

    def test_extra_recorded_reserves_do_not_change_the_selection(self):
        self.mark(self.cases)
        chosen, replaced, planned = members(self.root, self.cases)
        for key, scenes in self.ordered.items():
            accepted = [case.scene.scene_id for case in chosen[key]]
            self.assertEqual(list(dict.fromkeys(accepted)), [scene_id for scene_id, _ in scenes[:planned[key]]])
            self.assertEqual(replaced[key], [])
            self.assertTrue(all(case.role == 'planned' for case in chosen[key]))

    def test_the_index_counts_members_and_survives_a_recording_error(self):
        planned = [case for case in self.cases if case.role == 'planned']
        self.mark(planned)
        self.outcome(planned[:1], saturated=4, arm=2)               # touched the target with the hand: still usable
        self.outcome(planned[1:])
        self.mark(self.controls, usable=False)
        self.outcome(self.controls, status='refused', success=False,
                     teacher=dict(planning_failure=dict(rejected={'finger_obstacle': 3})))
        broken = self.scenes(self.key)[2][1][0]                       # a reserve whose recording raised
        self.mark([broken], usable=False, status='error')
        publish_json(self.root/'episodes'/broken.case_id/MANIFEST_FILE, dict(status='capture_error', error='x', ticks=3))
        index = build_index(self.root, recheck=[dict(case_id=planned[0].case_id, identical=True)])
        rows = {row['case_id']: row for row in index['cases']}
        self.assertEqual((rows[broken.case_id]['status'], rows[broken.case_id]['episode_status']), ('error', 'capture_error'))
        self.assertIsNone(rows[broken.case_id]['ticks'])
        self.assertEqual((index['totals']['errors'], index['totals']['members']), (1, len(planned)))
        self.assertEqual(index['gate'], dict(groups_filled=True, members_verified=True, no_errors=False,
                                             controls_fail_as_expected=True, recheck_identical=True))
        self.assertFalse(index['passed'])
        first = rows[planned[0].case_id]
        self.assertEqual((first['saturated_action_ticks'], first['arm_contact_ticks'], first['arm_environment_ticks']),
                         (4, 2, 0))
        stats = index['by_split'][planned[0].split]
        self.assertEqual((stats['saturated_action_episodes'], stats['arm_contact_episodes']), (1, 1))
        self.assertTrue(all(row['refusal'] == {'finger_obstacle': 3} for row in index['controls']))


if __name__ == '__main__':
    unittest.main()
