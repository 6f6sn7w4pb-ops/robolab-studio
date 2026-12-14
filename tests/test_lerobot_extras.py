"""LeRobot conversion of the lab training view v2: the extra fields and their defaults (NumPy only)."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('convert_to_lerobot', ROOT/'scripts'/'convert_p4_to_lerobot.py')
CONVERT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CONVERT)


class Demo(dict):
    """Stands in for an h5py demo group: datasets are read with [()], attributes live in .attrs."""
    def __init__(self, values, case_id='c'):
        super().__init__(values)
        self.attrs = dict(case_id=case_id)


def demo(expected=None):
    return Demo({
        'labels/expected_contact_g': np.arange(18, dtype=float).reshape(3, 6)/100 if expected is None else expected,
        'labels/part_center_g': np.ones((3, 3)),
        'labels/finger_part_mask': np.array([[0, 0], [1, 2], [3, 0]], np.uint8),
        'labels/nearest_surface/signed_distance_m': np.array([.1, .2, .3]),
        'labels/nearest_surface/point_gripper_m': np.zeros((3, 3)),
        'labels/correction': np.array([False, True, False]),
    })


class ExtraFieldTests(unittest.TestCase):
    def test_lab_views_get_every_field_and_p4_views_none(self):
        self.assertEqual(CONVERT.default_extras(CONVERT.LAB_SCHEMA), sorted(CONVERT.EXTRA_FIELDS))
        self.assertEqual(CONVERT.default_extras(CONVERT.P4_SCHEMA), [])
        self.assertEqual(set(CONVERT.READERS), {CONVERT.P4_SCHEMA, CONVERT.LAB_SCHEMA})

    def test_shapes_dtypes_and_values_match_the_features(self):
        extras = CONVERT.read_extras(demo(), sorted(CONVERT.EXTRA_FIELDS))
        for name, values in extras.items():
            feature = CONVERT.EXTRA_FIELDS[name].feature
            self.assertEqual((values.dtype, feature['dtype']), (np.float32, 'float32'))
            self.assertEqual(values.shape, (3,)+tuple(feature['shape']))
            self.assertEqual(len(feature['names']), feature['shape'][0])
        np.testing.assert_array_equal(extras['expected_contact'][1], np.arange(6, 12, dtype=np.float32)/100)
        np.testing.assert_array_equal(extras['finger_part_mask'][2], [3., 0.])
        np.testing.assert_array_equal(extras['correction'][:, 0], [0., 1., 0.])
        np.testing.assert_array_equal(extras['nearest_surface'][:, 0], np.float32([.1, .2, .3]))

    def test_a_one_element_field_read_back_as_a_scalar_still_matches(self):
        self.assertTrue(CONVERT.same_values(0., np.float32([0.])))              # LeRobot stores shape (1,) as a scalar
        self.assertTrue(CONVERT.same_values([.1, .2], np.float32([.1, .2])))
        self.assertFalse(CONVERT.same_values(1., np.float32([0.])))
        self.assertFalse(CONVERT.same_values([.1, .2, .3], np.float32([.1, .2])))

    def test_missing_expected_contacts_are_refused(self):
        bad = np.zeros((3, 6))
        bad[1] = np.nan                     # an episode without a grasp-stable tick
        with self.assertRaisesRegex(ValueError, 'expected_contact'):
            CONVERT.read_extras(demo(bad), ['expected_contact'])
        self.assertEqual(CONVERT.read_extras(demo(bad), ['part_center'])['part_center'].shape, (3, 3))



class JoinedViewsTests(unittest.TestCase):
    """One dataset from several training views (the 5,000-episode set: lab_2k and lab_c, DATA_GENERATOR_DESIGN_BC 4)."""

    def test_convert_and_verify_take_several_views_in_order(self):
        parser = CONVERT.build_parser()
        for command in ('convert', 'verify'):
            args = parser.parse_args([command, '--hdf5', 'a.hdf5', '--hdf5', 'b.hdf5', '--repo-id', 'robolab/x'])
            self.assertEqual(args.hdf5, ['a.hdf5', 'b.hdf5'])
        self.assertEqual(parser.parse_args(['convert', '--hdf5', 'a.hdf5', '--repo-id', 'robolab/x']).hdf5, ['a.hdf5'])
        args = parser.parse_args(['append-test', '--hdf5', 'a.hdf5', '--scratch-root', 'scratch'])
        self.assertEqual(args.hdf5, 'a.hdf5')                     # one view, as before


if __name__ == '__main__':
    unittest.main()
