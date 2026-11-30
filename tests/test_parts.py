"""Part tables, and the part verdict and metrics on an object with more than two parts (NumPy only)."""
from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np

from robolab.p4_parts import GEOM_PART, PART_TABLE, PARTS, REQUIRED_HOLD_S, TARGET, PartEvidence
from robolab.p5_eval import episode_metrics
from robolab.parts import PART_TYPES, Part, PartTable, part_label_zh, single_geom_parts

PERIOD = .05

# A made-up mug: two handles of one type, a body, and a bottom disk that belongs to no askable part.
MUG = PartTable('mug', (
    Part('handle_0', 'handle', ('mug_handle_0a', 'mug_handle_0b'), 0),
    Part('handle_1', 'handle', ('mug_handle_1',), 1),
    Part('body', 'body', ('mug_body',), 2),
    Part('bottom', 'other', ('mug_bottom',), 3, graspable=False),
))


def contact(finger, geom, force=1., role='finger_target', region='pad'):
    return dict(finger=finger, other_geom_name=geom, normal_force_N=force, load_bearing=True,
                pair_role=role, surface_region=region)


class Run:
    """Feed PartEvidence one tick at a time."""
    def __init__(self, requested, table=MUG):
        self.evidence = PartEvidence(requested, 0., sample_period_s=PERIOD, parts=table)
        self.index = 0

    def ticks(self, count, contacts=(), lift=0.):
        for _ in range(count):
            self.evidence.observe(dict(contacts=list(contacts), solver_step_start_time_s=round(self.index*PERIOD, 9),
                                       sample_index=self.index), lift)
            self.index += 1
        return self

    def result(self):
        return self.evidence.result()


HOLD_TICKS = int(REQUIRED_HOLD_S/PERIOD)+2


class PartTableTests(unittest.TestCase):
    def test_stepped_bar_table_is_the_legacy_two_part_mapping(self):
        self.assertEqual(PARTS, ('thick', 'thin'))
        self.assertEqual(GEOM_PART, {f'{TARGET}_thick': 'thick', f'{TARGET}_thin': 'thin'})
        self.assertEqual(list(GEOM_PART), [f'{TARGET}_thick', f'{TARGET}_thin'])
        self.assertEqual(PART_TABLE.askable_types(), ('thick', 'thin'))
        self.assertEqual(PART_TABLE.wrong_aim_for('thick'), 'thin')
        self.assertEqual(PART_TABLE.wrong_aim_for('thin'), 'thick')
        self.assertEqual(PART_TABLE.aim_for('thin'), 'thin')
        self.assertEqual(PART_TABLE, PartTable.from_description(PART_TABLE.describe()))

    def test_lookups_on_a_table_with_two_parts_of_one_type(self):
        self.assertEqual(MUG.askable_types(), ('handle', 'body'))
        self.assertEqual(MUG.aim_for('handle'), 'handle_0')
        self.assertEqual(MUG.wrong_aim_for('handle'), 'body')
        self.assertEqual(MUG.wrong_aim_for('body'), 'handle_0')
        self.assertEqual(MUG.other_names('handle'), ('body', 'bottom'))
        self.assertEqual(MUG.part_of_geom('mug_handle_0b'), 'handle_0')
        self.assertTrue(MUG.answers('handle_1', 'handle'))
        with self.assertRaises(ValueError):
            MUG.part_of_geom('mug_lid')
        with self.assertRaises(ValueError):
            MUG.check_requested('other')
        with self.assertRaises(ValueError):
            MUG.aim_for('rim')
        with self.assertRaises(ValueError):
            single_geom_parts('bar', [('a', 'handle')]).wrong_aim_for('handle')

    def test_invalid_tables_are_refused(self):
        handle = Part('h', 'handle', ('g',), 0)
        for parts in ((), (handle, Part('h', 'body', ('g2',), 1)), (Part('h', 'handle', ('g',), 1),),
                      (handle, Part('b', 'body', ('g',), 1)), (Part('h', 'spout', ('g',), 0),),
                      (Part('h', 'other', ('g',), 0),), (Part('h', 'handle', (), 0),), (Part('Grip', 'handle', ('g',), 0),)):
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                PartTable('x', parts)

    def test_center_is_the_geom_center_or_the_mean_of_several(self):
        names = ['mug_handle_0a', 'mug_handle_0b', 'mug_handle_1']
        model = SimpleNamespace(geom=lambda name: SimpleNamespace(id=names.index(name)))
        data = SimpleNamespace(geom_xpos=np.array([[0., 0, 0], [.02, 0, .04], [1., 2, 3]]))
        np.testing.assert_array_equal(MUG.center_world(model, data, 'handle_1'), [1., 2, 3])
        np.testing.assert_allclose(MUG.center_world(model, data, 'handle_0'), [.01, 0, .02])

    def test_model_check_finds_unlabelled_and_missing_geoms(self):
        geoms = ['mug_handle_0a', 'mug_handle_0b', 'mug_handle_1', 'mug_body', 'mug_bottom', 'mug_lid', 'floor']
        bodies = [1, 1, 1, 1, 1, 1, 0]

        def model(names, owners):
            return SimpleNamespace(body=lambda name: SimpleNamespace(id=1), ngeom=len(names), geom_bodyid=owners,
                                   geom=lambda index: SimpleNamespace(name=names[index]))
        with self.assertRaisesRegex(ValueError, r"unlabelled \['mug_lid'\]"):
            MUG.check_model(model(geoms, bodies))
        MUG.check_model(model(geoms[:5]+geoms[6:], bodies[:5]+bodies[6:]))
        with self.assertRaisesRegex(ValueError, r"missing \['mug_bottom'\]"):
            MUG.check_model(model(geoms[:4], bodies[:4]))

    def test_display_labels(self):
        self.assertEqual(part_label_zh('thick'), '粗端')
        self.assertEqual(part_label_zh('handle_1'), 'handle_1')
        self.assertEqual(part_label_zh('rim'), '口沿')
        self.assertEqual(part_label_zh('spout'), 'spout')
        self.assertTrue(all(len(value) == 2 for value in PART_TYPES.values()))


class MultiPartEvidenceTests(unittest.TestCase):
    def test_either_part_of_the_requested_type_passes(self):
        for geoms in (('mug_handle_0a', 'mug_handle_0b'), ('mug_handle_1', 'mug_handle_1')):
            with self.subTest(geoms=geoms):
                pads = (contact('finger_1', geoms[0]), contact('finger_2', geoms[1]))
                result = Run('handle').ticks(5).ticks(HOLD_TICKS, pads, lift=.15).result()
                self.assertTrue(result['passed'] and result['part_matched'])
                self.assertEqual(result['requested_part'], 'handle')
                self.assertEqual(len(result['held_parts']), 1)
                self.assertIsNotNone(result['first_match_sample_index'])

    def test_pads_on_two_different_parts_of_one_type_hold_no_part(self):
        pads = (contact('finger_1', 'mug_handle_0a'), contact('finger_2', 'mug_handle_1'))
        result = Run('handle').ticks(HOLD_TICKS, pads, lift=.15).result()
        self.assertFalse(result['passed'] or result['part_matched'])
        self.assertTrue(result['lifted'])
        self.assertEqual(result['held_parts'], [])

    def test_another_type_or_an_unaskable_geom_does_not_pass(self):
        body = (contact('finger_1', 'mug_body'), contact('finger_2', 'mug_body'))
        result = Run('handle').ticks(HOLD_TICKS, body, lift=.15).result()
        self.assertFalse(result['passed'])
        self.assertEqual(result['held_parts'], ['body'])
        mixed = (contact('finger_1', 'mug_handle_1'), contact('finger_2', 'mug_handle_1'),
                 contact('finger_2', 'mug_bottom'))
        result = Run('handle').ticks(HOLD_TICKS, mixed, lift=.15).result()
        self.assertFalse(result['passed'])
        self.assertEqual(result['held_parts'], [])

    def test_light_and_non_pad_contacts_are_ignored(self):
        pads = (contact('finger_1', 'mug_body'), contact('finger_2', 'mug_body'),
                contact('finger_1', 'mug_bottom', force=.1), contact('finger_2', 'mug_handle_1', region='other_finger'))
        self.assertTrue(Run('body').ticks(HOLD_TICKS, pads, lift=.15).result()['passed'])

    def test_unknown_target_geom_and_request_are_errors(self):
        with self.assertRaises(ValueError):
            Run('handle').ticks(1, (contact('finger_1', 'mug_lid'),))
        with self.assertRaises(ValueError):
            Run('rim')
        with self.assertRaises(ValueError):
            Run('other')


@dataclass
class Case:
    part: str


def outcome(contacted, held):
    return dict(contacted_parts=list(contacted), held_parts=list(held), lifted=True, finger_obstacle_frames=0,
                first_match_sample_index=100 if held else None, max_lift_m=.15)


def rows(ticks=40):
    return [dict(tick=tick, action=[0.]*6+[-1.], obstacle_position_m=[.1, .2, .03],
                 target_pose=[0., 0., .02, 1., 0., 0., 0.], finger_target_contacts=int(tick >= 30))
            for tick in range(ticks)]


class MultiPartMetricTests(unittest.TestCase):
    def test_holding_any_part_of_the_requested_type_is_success(self):
        metrics = episode_metrics(Case('handle'), outcome(['handle_1'], ['handle_1']), rows(), parts=MUG)
        self.assertTrue(metrics['success'] and metrics['part_hit'])
        self.assertFalse(metrics['wrong_part_contacted'])
        self.assertEqual(metrics['failure_reasons'], [])

    def test_touching_any_other_part_is_a_wrong_part_contact(self):
        for other in ('body', 'bottom'):
            with self.subTest(other=other):
                metrics = episode_metrics(Case('handle'), outcome(['handle_0', other], ['handle_0']), rows(), parts=MUG)
                self.assertTrue(metrics['success'] and metrics['part_hit'] and metrics['wrong_part_contacted'])

    def test_holding_another_type_fails_with_the_usual_reasons(self):
        metrics = episode_metrics(Case('handle'), outcome(['body'], ['body']), rows(), parts=MUG)
        self.assertFalse(metrics['success'] or metrics['part_hit'])
        self.assertEqual(metrics['failure_reasons'], ['requested_part_not_contacted', 'other_part_contacted',
                                                      'requested_part_not_held', 'other_part_held'])

    def test_stepped_bar_is_the_default_table(self):
        default = episode_metrics(Case('thin'), outcome(['thick'], ['thick']), rows())
        explicit = episode_metrics(Case('thin'), outcome(['thick'], ['thick']), rows(), parts=PART_TABLE)
        self.assertEqual(default, explicit)


if __name__ == '__main__':
    unittest.main()
