"""Data plan v2: cases, pairing, phrasing, reserves, controls and the leak audit (NumPy only)."""
from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import patch

import math

from robolab.grasp_teacher import correction_settings
from robolab.lab_collection import groups
from robolab.lab_dataset import (CATEGORIES, LAB_PLANS, PART_NAMES, RESERVE_CONFIDENCE, RESERVE_MIN, TEMPLATES,
                                 Category, audit_plan, audit_separation, keep_out_clearance, part_heading_deg,
                                 plan_cases, plan_document, reserve_count, scene_yield, sector)
from robolab.lab_sampling import scene_report

DOCUMENT, CASES, CONTROLS = plan_document('a0')
PLANNED = [case for case in CASES if case.role == 'planned']
A0_PLAN_SHA256 = '08d95c60df34aa8fb7f6bd069ec4a85175eba520ad4b11af47fef0a764f6f0b9'
# the collected lab_test and lab_2k datasets (phase A5) depend on these: phase C vocabulary must not change them
LAB_TEST_PLAN_SHA256 = '09177b2f659528262e47d0708482419bb42fb341a7da88577909530244d59193'
LAB_2K_PLAN_SHA256 = '12f135e63f9524c18e82f58156581a84107f2372dced50276d4df85eecbca71b'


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
        self.assertEqual(DOCUMENT['plan_sha256'], A0_PLAN_SHA256)       # the collected a0 dataset depends on it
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


class LabPlanTests(unittest.TestCase):
    """The phase A5 plans of the ten categories (design sections 6.1 and 6.2)."""

    @classmethod
    def setUpClass(cls):
        cls.test_document, cls.test_cases, cls.controls = plan_document('lab_test')
        cls.dev_document, cls.dev_cases, _ = plan_document('lab_2k')       # audited against lab_test as well

    @staticmethod
    def planned(cases):
        return [case for case in cases if case.role == 'planned']

    def test_split_sizes_and_phrasing_cells(self):
        test = self.planned(self.test_cases)
        self.assertEqual(Counter(case.split for case in test),
                         {'test_instance': 120, 'test_category': 240, 'test_part': 120})
        for split, total in Counter(case.split for case in test).items():
            self.assertEqual(Counter(case.phrasing for case in test if case.split == split),
                             {'seen': total//2, 'held_out': total//2})
        self.assertEqual(Counter(case.category for case in test if case.split == 'test_category'),
                         {'spray_can': 80, 'saucepan': 80, 'dumbbell': 80})
        self.assertEqual(Counter(case.category for case in test if case.split == 'test_part'),
                         {'mug': 60, 'tumbler': 60})
        self.assertEqual(len(self.controls), 4)
        dev = self.planned(self.dev_cases)
        self.assertEqual(Counter(case.split for case in dev), {'train': 2000, 'validation': 120})
        per_category = Counter(case.category for case in dev if case.split == 'train')
        self.assertEqual(set(per_category), {'stepped_bar', 'mug', 'tumbler', 'bottle', 'hammer', 'frying_pan',
                                             'flashlight'})
        self.assertLessEqual(max(per_category.values())-min(per_category.values()), 4)
        self.assertTrue(all(case.phrasing == 'seen' for case in dev))
        self.assertEqual(plan_document('lab_test')[0]['plan_sha256'], self.test_document['plan_sha256'])

    def test_collected_plans_keep_their_digests(self):
        self.assertEqual(self.test_document['plan_sha256'], LAB_TEST_PLAN_SHA256)
        self.assertEqual(self.dev_document['plan_sha256'], LAB_2K_PLAN_SHA256)
        self.assertEqual(set(self.dev_document['part_names']), set(PART_NAMES))        # phase A words only

    def test_held_out_categories_and_parts_stay_in_their_splits(self):
        for case in self.test_cases+self.dev_cases:
            category = CATEGORIES[case.category]
            self.assertEqual(category.held_out, case.split == 'test_category', case.case_id)
            self.assertEqual(case.part == 'rim', case.split == 'test_part', case.case_id)
            self.assertIn(category.noun, case.instruction_en)
            self.assertNotIn('gripping it by the grip', case.instruction_en)
        pairs = {}
        for case in self.dev_cases:
            pairs.setdefault(case.scene.scene_id, set()).add(case.part)
        for scene_id, parts in pairs.items():
            self.assertEqual(parts, set(CATEGORIES[scene_id.split('/')[0]].askable), scene_id)
        leak = replace(self.planned(self.dev_cases)[0], instruction_en='Pick up the spray can by its thick end.')
        with self.assertRaisesRegex(ValueError, 'held-out category name'):
            audit_plan([leak])

    def test_groups_keep_their_size_and_have_enough_reserves(self):
        ordered, planned = groups(self.test_cases+self.dev_cases)
        for plan in ('lab_test', 'lab_2k'):
            for category, splits in LAB_PLANS[plan].items():
                for split, count in splits.items():
                    phrasings = ('seen', 'held_out') if split.startswith('test') else (None,)
                    for phrasing in phrasings:
                        middle = f'{split}/{phrasing}' if phrasing else split
                        keys = ([f'{category}/{family}/{middle}' for family in CATEGORIES[category].families]
                                or [f'{category}/{middle}'])
                        for key in keys:
                            with self.subTest(group=key):
                                self.assertEqual(planned[key], count//len(phrasings))
                                reserves = len(ordered[key])-planned[key]
                                self.assertEqual(reserves, reserve_count(planned[key],
                                                                         scene_yield(CATEGORIES[category], split)))
        self.assertFalse(any(key.startswith('mug/') and ('ring' in key or 'd_handle' in key) for key in planned))

    def test_reserves_cover_the_measured_failures(self):
        def enough(planned, reserves, rate):
            total = planned+reserves
            return math.fsum(math.comb(total, k)*rate**k*(1-rate)**(total-k) for k in range(planned, total+1))

        for planned, rate in ((143, .75), (4, .70), (40, .90), (1, .85)):
            reserves = reserve_count(planned, rate)
            self.assertGreaterEqual(reserves, RESERVE_MIN)
            self.assertGreaterEqual(enough(planned, reserves, rate), RESERVE_CONFIDENCE)
            if reserves > RESERVE_MIN:
                self.assertLess(enough(planned, reserves-1, rate), RESERVE_CONFIDENCE)

    def test_development_and_test_plans_share_no_instance(self):
        test_bar, dev_bar = self.test_cases[0], self.dev_cases[0]          # both box_step stepped bars
        self.assertEqual((test_bar.scene.family, dev_bar.scene.family), ('box_step', 'box_step'))
        copied = replace(dev_bar, scene=replace(dev_bar.scene, bar=test_bar.scene.bar))
        with self.assertRaisesRegex(ValueError, 'object instance'):
            audit_separation([copied], self.test_cases)

    def test_object_part_directions(self):
        by_scene = {}
        for case in self.dev_cases:
            by_scene.setdefault(case.scene.scene_id, {})[case.part] = case.scene
        mug = next(parts['handle'] for key, parts in by_scene.items() if key.startswith('mug/'))
        handle, body = part_heading_deg(mug, 'handle'), part_heading_deg(mug, 'body')
        self.assertAlmostEqual(abs((handle-body+180) % 360-180), 180., delta=1.)      # opposite sides
        self.assertAlmostEqual(handle, mug.yaw_deg % 360., delta=1.)                 # the handle is along +x
        tumbler = next(parts['body'] for key, parts in by_scene.items() if key.startswith('tumbler/'))
        self.assertAlmostEqual(part_heading_deg(tumbler, 'body'), tumbler.yaw_deg % 360., delta=1e-9)
        hammer = next(parts['head'] for key, parts in by_scene.items() if key.startswith('hammer/'))
        head, grip = part_heading_deg(hammer, 'head'), part_heading_deg(hammer, 'handle')
        self.assertAlmostEqual(abs((head-grip+180) % 360-180), 180., delta=1.)



class PhaseCVocabularyTests(unittest.TestCase):
    """DATA_GENERATOR_DESIGN_BC.md 2.3: the odd shapes' categories and part words."""

    def test_every_category_names_its_parts(self):
        from robolab.lab_dataset import ALL_PART_NAMES, PART_NAMES_C, PHASE_C_CATEGORIES
        from robolab.objects import CATEGORY_CLASSES
        from robolab.parts import PART_TYPES

        self.assertEqual(PHASE_C_CATEGORIES, {name for name, cls in CATEGORY_CLASSES.items()
                                              if cls.__module__.endswith('odd_shapes')})
        self.assertFalse(set(PART_NAMES) & set(PART_NAMES_C))
        for name in PHASE_C_CATEGORIES:
            category = CATEGORIES[name]
            with self.subTest(category=name):
                for part in category.askable:
                    self.assertIn(part, PART_TYPES)
                    seen, held_out = ALL_PART_NAMES[part]
                    self.assertTrue(seen and held_out)
                target = CATEGORY_CLASSES[name].sample(f'{name}/0')
                offered = {part.part_type for part in target.part_table().parts if part.graspable}
                if name == 'block_cluster':
                    self.assertLessEqual(offered, set(category.askable))     # one cluster offers some kinds
                else:
                    self.assertEqual(offered, set(category.askable))
        self.assertEqual({name for name in PHASE_C_CATEGORIES if CATEGORIES[name].held_out}, {'t_block'})
        self.assertEqual(CATEGORIES['t_block'].askable, CATEGORIES['l_block'].askable)   # seen words, new shape

    def test_held_out_words_never_show_in_seen_wording(self):
        """The audit looks for held-out names and nouns inside development instructions, as substrings."""
        from robolab.lab_dataset import ALL_PART_NAMES

        seen = {name for names, _ in ALL_PART_NAMES.values() for name in names}
        held_out = {name for _, names in ALL_PART_NAMES.values() for name in names}
        self.assertFalse(seen & held_out)
        nouns = {category.noun.lower() for category in CATEGORIES.values() if not category.held_out}
        held_nouns = {category.noun.lower() for category in CATEGORIES.values() if category.held_out}
        wording = seen | nouns | {template.lower() for template in TEMPLATES['seen']}
        for word in held_out | held_nouns:
            with self.subTest(word=word):
                self.assertFalse(any(word in text for text in wording))

    def test_plans_record_the_words_they_use(self):
        from robolab.lab_dataset import ALL_PART_NAMES, plan_part_names

        self.assertIs(plan_part_names(['mug', 'hammer']), PART_NAMES)
        self.assertIs(plan_part_names(['mug', 'l_block']), ALL_PART_NAMES)



class PhaseCPlanTests(unittest.TestCase):
    """DATA_GENERATOR_DESIGN_BC.md 4: lab_c (the odd shapes' training and validation) and lab_test_c."""

    @classmethod
    def setUpClass(cls):
        cls.dev_document, cls.dev_cases, _ = plan_document('lab_c')          # audited against lab_test_c as well
        cls.test_document, cls.test_cases, _ = plan_document('lab_test_c')

    @staticmethod
    def planned(cases):
        return [case for case in cases if case.role == 'planned']

    def test_counts_per_category_and_split(self):
        from robolab.lab_dataset import C_TRAINING

        dev = self.planned(self.dev_cases)
        for split, per in (('train', 376), ('validation', 18)):
            self.assertEqual(Counter(case.category for case in dev if case.split == split), {name: per for name in C_TRAINING})
        self.assertTrue(all(case.phrasing == 'seen' for case in dev))
        test = self.planned(self.test_cases)
        self.assertEqual(Counter(case.category for case in test if case.split == 'test_instance'),
                         {name: 16 for name in C_TRAINING})
        self.assertEqual(Counter(case.category for case in test if case.split == 'test_category'), {'t_block': 120})
        for split in ('test_instance', 'test_category'):
            phrasing = Counter(case.phrasing for case in test if case.split == split)
            self.assertEqual(phrasing['seen'], phrasing['held_out'])
        for scene_id, group in by_scene(dev+test).items():
            self.assertEqual(len(group), 2, scene_id)                  # every scene asks two parts

    def test_a_cluster_is_asked_only_for_the_parts_it_has(self):
        clusters = [case for case in self.dev_cases+self.test_cases if case.category == 'block_cluster']
        self.assertTrue(clusters)
        for case in clusters:
            have = {part.part_type for part in case.scene.target.part_table().parts if part.graspable}
            self.assertIn(case.part, have, case.case_id)
        self.assertEqual({case.part for case in clusters}, set(CATEGORIES['block_cluster'].askable))

    def test_phase_c_plans_record_their_words_and_yields(self):
        from robolab.lab_dataset import ALL_PART_NAMES, SCENE_YIELD, SCENE_YIELD_C

        self.assertEqual(set(self.dev_document['part_names']), set(ALL_PART_NAMES))
        self.assertEqual(self.dev_document['scene_yield'], {**SCENE_YIELD, **SCENE_YIELD_C})
        self.assertEqual(self.dev_document['separate_from'], 'lab_test_c')

    def test_direction_balance_allows_chance_in_small_groups(self):
        from robolab.lab_dataset import unbalanced

        self.assertFalse(unbalanced([22, 14, 14, 5]))     # a cluster's ball in lab_c: 55 episodes, within chance
        self.assertTrue(unbalanced([20, 20, 15, 0]))      # an empty quarter is not chance
        self.assertTrue(unbalanced([60, 60, 65, 15]))     # phase A sizes: the 10 % rule decides, as before
        self.assertFalse(unbalanced([30, 0, 0, 0]))       # too few to judge


if __name__ == '__main__':
    unittest.main()
