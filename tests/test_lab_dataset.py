"""Data plan v2: cases, pairing, phrasing, reserves, controls and the leak audit (NumPy only)."""
from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import patch

from robolab.grasp_teacher import correction_settings
from robolab.lab_dataset import (CATEGORIES, PART_NAMES, TEMPLATES, Category, audit_plan, keep_out_clearance,
                                 plan_cases, plan_document, sector)
from robolab.lab_sampling import scene_report

DOCUMENT, CASES, CONTROLS = plan_document('a0')
PLANNED = [case for case in CASES if case.role == 'planned']


def by_scene(cases):
    groups = {}
    for case in cases:
        groups.setdefault(case.scene.scene_id, []).append(case)
    return groups


class PlanTests(unittest.TestCase):
    def test_counts_reserves_and_repeatability(self):
        counts = Counter(case.split for case in PLANNED)
        self.assertEqual(counts, {'train': 180, 'validation': 24, 'test_instance': 60})
        reserves = Counter(case.split for case in CASES if case.role == 'reserve')
        self.assertEqual(reserves, {'train': 36, 'validation': 18, 'test_instance': 18})     # 20%, at least 3
        self.assertEqual(len(CONTROLS), 4)
        self.assertEqual(plan_document('a0')[0]['plan_sha256'], DOCUMENT['plan_sha256'])
        self.assertNotEqual(plan_document('a0', seed=1)[0]['plan_sha256'], DOCUMENT['plan_sha256'])

    def test_pairs_differ_only_in_the_part_word(self):
        for scene_id, group in by_scene(CASES).items():
            with self.subTest(scene=scene_id):
                self.assertEqual(sorted(case.part for case in group), ['thick', 'thin'])
                thick, thin = sorted(group, key=lambda case: case.part)
                self.assertEqual(thick.template, thin.template)
                self.assertEqual(thick.instruction_en.replace(thick.part_name, '#'),
                                 thin.instruction_en.replace(thin.part_name, '#'))
                self.assertEqual(PART_NAMES['thick'][0].index(thick.part_name) if thick.phrasing == 'seen'
                                 else PART_NAMES['thick'][1].index(thick.part_name),
                                 PART_NAMES['thin'][0].index(thin.part_name) if thin.phrasing == 'seen'
                                 else PART_NAMES['thin'][1].index(thin.part_name))

    def test_phrasing_by_split(self):
        for case in PLANNED:
            pool = TEMPLATES[case.phrasing]
            self.assertIn(case.template, pool)
            self.assertTrue(case.instruction_en.startswith(('Pick', 'Grasp', 'Lift', 'Take', 'Raise')))
            if case.split in ('train', 'validation'):
                self.assertEqual(case.phrasing, 'seen')
        test = [case for case in PLANNED if case.split == 'test_instance']
        self.assertEqual(sum(case.phrasing == 'held_out' for case in test), len(test)//2)
        self.assertTrue(all('bar' in case.instruction_en for case in CASES))

    def test_corrections_follow_the_teacher_and_directions_are_balanced(self):
        for case in CASES:
            self.assertEqual(case.correction_planned, correction_settings(case.case_id) is not None)
        train = [case for case in PLANNED if case.split == 'train']
        self.assertAlmostEqual(sum(case.correction_planned for case in train)/len(train), .2, delta=.06)
        for part in ('thick', 'thin'):
            counts = Counter(sector(case.scene, case.part) for case in train if case.part == part)
            self.assertEqual(sorted(counts), [0, 1, 2, 3])
            self.assertGreaterEqual(min(counts.values()), .1*sum(counts.values()))

    def test_controls_block_the_aimed_part(self):
        for control in CONTROLS:
            with self.subTest(control=control.case_id):
                obstacle = control.scene.obstacles[0]
                self.assertEqual((control.split, control.expected), ('control', 'blocked_failure'))
                self.assertLess(keep_out_clearance(control.scene.bar, (control.scene.x_from_base_m, control.scene.y_m),
                                                   control.scene.yaw_deg, (obstacle.x_from_base_m, obstacle.y_m),
                                                   obstacle.half_size_m), 0.)
                report = scene_report(control.scene)
                self.assertTrue(report['target_in_view'] and report['obstacles'][0]['in_view']
                                and report['obstacles'][0]['on_table'])


class AuditTests(unittest.TestCase):
    def leaks(self, cases, controls=CONTROLS):
        with self.assertRaises(ValueError) as caught:
            audit_plan(cases, controls)
        return str(caught.exception)

    def test_held_out_phrasing_in_training_is_refused(self):
        first = PLANNED[0]
        held = TEMPLATES['held_out'][0]
        bad = [replace(case, template=held, instruction_en=held.format(object='bar', part=case.part_name))
               if case.scene.scene_id == first.scene.scene_id else case for case in CASES]
        self.assertIn('leaks', self.leaks(bad))
        mixed = [replace(case, template=held) if case is first else case for case in CASES]
        self.assertIn('Paired cases differ', self.leaks(mixed))       # one half of a pair changed alone
        synonym = replace(first, part_name='wider end',
                          instruction_en=first.template.format(object='bar', part='wider end'))
        self.assertIn('leaks', self.leaks([synonym if case is first else case for case in CASES]))

    def test_held_out_part_type_and_category_are_refused(self):
        first = PLANNED[0]
        rim = replace(first, part='rim', part_name='rim', instruction_en=first.template.format(object='bar', part='rim'))
        self.assertIn('part type', self.leaks([rim if case is first else case for case in CASES]))
        held = dict(CATEGORIES, stepped_bar=Category('stepped_bar', 'bar', CATEGORIES['stepped_bar'].families, True,
                                                     ('thick', 'thin')))
        with patch.dict('robolab.lab_dataset.CATEGORIES', held, clear=True):
            self.assertIn('category', self.leaks(CASES))

    def test_duplicate_instances_and_ambiguous_prompts_are_refused(self):
        a, b = by_scene(PLANNED).values().__iter__().__next__(), list(by_scene(PLANNED).values())[1]
        copied = [replace(case, scene=replace(case.scene, bar=a[0].scene.bar)) for case in b]
        rest = [case for case in CASES if case.scene.scene_id != b[0].scene.scene_id]
        self.assertIn('instance', self.leaks(rest+copied))
        first = PLANNED[0]
        other = next(case for case in PLANNED if case.part != first.part)
        clash = replace(other, instruction_en=first.instruction_en)
        self.assertIn('two part types', self.leaks([clash if case is other else case for case in CASES]))

    def test_controls_must_block_and_training_directions_must_vary(self):
        control = CONTROLS[0]
        moved = replace(control, scene=replace(control.scene, obstacles=(replace(control.scene.obstacles[0],
                                                                                   x_from_base_m=.69, y_m=.39),)))
        self.assertIn('keep-out', self.leaks(CASES, [moved]+list(CONTROLS[1:])))
        same = [replace(case, scene=replace(case.scene, yaw_deg=10.)) if case.split == 'train' else case
                for case in CASES]
        self.assertIn('unbalanced', self.leaks(same))


if __name__ == '__main__':
    unittest.main()
