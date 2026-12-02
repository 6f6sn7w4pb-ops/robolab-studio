"""Parametric objects (phase A): sampling, part tables and the physical constraints of design 3.2 (NumPy only)."""
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from robolab.objects import CATEGORY_CLASSES, OBJECT_BODY, Mug, Tumbler, object_from_description
from robolab.objects.base import quat_matrix
from robolab.objects.cup import BOTTOM_LIFT_M, RIM_HEIGHT_M, ring_handle
from robolab.objects.rest import rest_placement

INSTANCES = 120
MAX_GRASP_WIDTH_M = .07                  # Franka Hand opens 8 cm; 1 cm margin (design 3.2)


def samples(cls):
    return [cls.sample(f'{cls.category}/{index}') for index in range(INSTANCES)]


def z_range(geoms):
    boxes = [geom.aabb() for geom in geoms]
    return min(low[2] for low, _ in boxes), max(high[2] for _, high in boxes)


class SamplingTests(unittest.TestCase):
    def test_registry_reproducibility_and_round_trip(self):
        self.assertEqual(set(CATEGORY_CLASSES), {'mug', 'tumbler'})
        for cls in (Mug, Tumbler):
            first = cls.sample(f'{cls.category}/7')
            self.assertEqual(first, cls.sample(f'{cls.category}/7'))
            self.assertNotEqual(first, cls.sample(f'{cls.category}/8'))
            self.assertNotEqual(first, cls.sample(f'{cls.category}/7', seed=1))
            self.assertEqual(object_from_description(first.describe()), first)
        with self.assertRaises(ValueError):
            object_from_description(dict(Mug().describe(), colour='red'))

    def test_parameter_ranges(self):
        for mug in samples(Mug):
            self.assertTrue(.065 <= mug.outer_diameter_m <= .070 and .070 <= mug.height_m <= .100)
            self.assertTrue(.004 <= mug.wall_m <= .006 and mug.handle_style in ('d', 'ring'))
        for tumbler in samples(Tumbler):
            self.assertTrue(.065 <= tumbler.outer_diameter_m <= .070 and .090 <= tumbler.height_m <= .120)
            self.assertTrue(.004 <= tumbler.wall_m <= .005)
        self.assertEqual({mug.handle_style for mug in samples(Mug)}, {'d', 'ring'})

    def test_placements_are_reproducible_and_on_the_table_range(self):
        for index in range(50):
            x, y, yaw = rest_placement(f'mug/{index}', 1)
            self.assertTrue(.30 <= x <= .70 and -.40 <= y <= .40 and 0. <= yaw < 360.)
        self.assertEqual(rest_placement('mug/3', 1), rest_placement('mug/3', 1))


class PartTableTests(unittest.TestCase):
    def test_every_geom_belongs_to_one_part(self):
        for cls, types in ((Mug, ['handle', 'body', 'rim', 'other']), (Tumbler, ['body', 'rim', 'other'])):
            for target in samples(cls)[:20]:
                table = target.part_table()
                self.assertEqual(table.body, OBJECT_BODY)
                self.assertEqual([part.part_type for part in table.parts], types)
                self.assertEqual(sum(len(part.geoms) for part in table.parts), len(target.geoms()))
                self.assertEqual(table.askable_types(), tuple(types[:-1]))     # the bottom is never asked for
                self.assertEqual(len(table.part('rim').geoms), 24)
        broken = type('Broken', (Mug,), {'parts': (('body', 'body', True), ('rim', 'rim', True),
                                                   ('bottom', 'other', False))})
        with self.assertRaises(ValueError):
            broken().part_table()                              # the handle geoms belong to no declared part


class PhysicalConstraintTests(unittest.TestCase):
    def test_cups_stand_on_the_wall_and_the_bottom_floats(self):
        for target in samples(Mug)+samples(Tumbler):
            geoms = target.geoms()
            wall = [geom for geom in geoms if geom.part in ('body', 'rim')]
            bottom = [geom for geom in geoms if geom.part == 'bottom']
            self.assertAlmostEqual(z_range(wall)[0], 0., places=12)
            self.assertAlmostEqual(z_range(bottom)[0], BOTTOM_LIFT_M, places=12)
            self.assertAlmostEqual(z_range(geoms)[1], target.height_m, places=12)
            self.assertAlmostEqual(z_range([geom for geom in geoms if geom.part == 'rim'])[0],
                                   target.height_m-RIM_HEIGHT_M, places=12)

    def test_grasp_widths(self):
        for target in samples(Mug)+samples(Tumbler):
            body = np.concatenate([geom.corners() for geom in target.geoms() if geom.part == 'body'])
            across = np.ptp(body[:, 1])                       # the body measured across the handle plane
            self.assertLessEqual(across, MAX_GRASP_WIDTH_M+1e-9)
            self.assertGreaterEqual(across, .065-1e-9)

    def test_handles_leave_room_and_stay_below_the_rim(self):
        for mug in samples(Mug):
            low, high = mug.handle_band()
            self.assertGreaterEqual(high-low, .025-1e-9)
            handle = [geom for geom in mug.geoms() if geom.part == 'handle']
            self.assertLessEqual(z_range(handle)[1], mug.height_m-RIM_HEIGHT_M+1e-9)
            self.assertGreater(z_range(handle)[0], 0.)
            inner = max(geom.aabb()[1][0] for geom in handle)-mug.handle_bar_m-mug.outer_diameter_m/2
            self.assertGreaterEqual(inner, .025-1e-9)        # the outer bar stays at least 2.5 cm from the wall

    def test_ring_handles_are_closed_chains(self):
        mug = next(mug for mug in samples(Mug) if mug.handle_style == 'ring')
        low, high = mug.handle_band()
        ends = []
        for geom in ring_handle(mug.outer_diameter_m/2, mug.wall_m, low, high, mug.handle_reach_m, mug.handle_bar_m,
                                mug.handle_width_m):
            axis = quat_matrix(geom.quat)[:, 2]*geom.size[1]
            ends.append((np.asarray(geom.pos)-axis, np.asarray(geom.pos)+axis))
        for (_, end), (start, _) in zip(ends, ends[1:]):
            np.testing.assert_allclose(end, start, atol=1e-12)
        self.assertAlmostEqual(ends[0][0][0]-mug.handle_bar_m/2, mug.outer_diameter_m/2-mug.wall_m, places=12)


class BuildTests(unittest.TestCase):
    def test_mjcf_body(self):
        mug = Mug.sample('mug/1')
        world = ET.Element('worldbody')
        body = mug.build(world, OBJECT_BODY, (.1, .2, .741), (1., 0., 0., 0.))
        self.assertEqual(body.find('freejoint').get('name'), OBJECT_BODY+'_joint')
        names = [geom.get('name') for geom in body.findall('geom')]
        self.assertEqual(names, [f'{OBJECT_BODY}_{geom.name}' for geom in mug.geoms()])
        self.assertEqual(set(names), {name for part in mug.part_table().parts for name in part.geoms})
        self.assertTrue(all(geom.get('group') == '1' for geom in body.findall('geom')))


if __name__ == '__main__':
    unittest.main()
