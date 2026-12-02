"""Grasp options of the parametric objects and the object scene sampler (NumPy only)."""
import math
import unittest

import numpy as np

from robolab.lab_sampling import (OBJECT_KEEP_OUT_M, _View, _lift, _on_table, object_corners, object_keep_out_clearance,
                                  sample_object_scene)
from robolab.lab_scene import LAB_BASE_XY
from robolab.objects import Mug, Tumbler
from robolab.objects.base import FINGERTIP_BELOW_SITE_M, PAD_ABOVE_SITE_M, PAD_BELOW_SITE_M
from robolab.objects.cup import PAD_MARGIN_M, RIM_HEIGHT_M, RIM_OUTWARD_M, RIM_PAD_CENTRE_BELOW_TOP_M, TABLE_GAP_M

CUPS = [Mug.sample(f'mug/{i}') for i in range(60)]+[Tumbler.sample(f'tumbler/{i}') for i in range(60)]
MUGS = [cup for cup in CUPS if isinstance(cup, Mug)]


def pads(option):
    z = option.position[2]
    return z-PAD_BELOW_SITE_M, z+PAD_ABOVE_SITE_M


class CupGraspTests(unittest.TestCase):
    def test_body_grasps_keep_the_pads_on_the_body(self):
        for cup in CUPS:
            options = cup.grasp_options('body')
            self.assertTrue(options)
            for option in options:
                low, high = pads(option)
                self.assertGreaterEqual(low, PAD_MARGIN_M-1e-12)
                self.assertLessEqual(high, cup.height_m-RIM_HEIGHT_M-PAD_MARGIN_M+1e-12)
                self.assertGreaterEqual(option.position[2]-FINGERTIP_BELOW_SITE_M, TABLE_GAP_M-1e-12)
                self.assertAlmostEqual(option.width_m, cup.outer_diameter_m)
                self.assertAlmostEqual(np.linalg.norm(option.closing), 1.)
                self.assertEqual(option.closing[2], 0.)
                remainder = math.degrees(math.atan2(option.closing[1], option.closing[0])) % 15
                self.assertLess(min(remainder, 15-remainder), 1e-6)       # closing on two flat wall faces

    def test_mug_body_grasps_close_across_the_handle_plane(self):
        for mug in MUGS:
            for option in mug.grasp_options('body'):
                self.assertLessEqual(abs(option.closing[0]), math.cos(math.radians(45.))+1e-12)

    def test_rim_grasps_one_finger_inside(self):
        for cup in CUPS:
            options = cup.grasp_options('rim')
            self.assertTrue(options)
            for option in options:
                low, high = pads(option)
                self.assertGreaterEqual(low, cup.height_m-RIM_HEIGHT_M+.005)          # well clear of the body
                self.assertAlmostEqual((low+high)/2, cup.height_m-RIM_PAD_CENTRE_BELOW_TOP_M)
                radial = np.asarray(option.position[:2])
                self.assertAlmostEqual(np.linalg.norm(radial), cup.outer_diameter_m/2-cup.wall_m/2+RIM_OUTWARD_M)
                np.testing.assert_allclose(np.asarray(option.closing[:2]), radial/np.linalg.norm(radial), atol=1e-12)
                self.assertAlmostEqual(option.width_m, cup.wall_m)
                if isinstance(cup, Mug):                  # away from the handle at +x
                    self.assertGreaterEqual(abs(math.degrees(math.atan2(radial[1], radial[0]))), 120.-1e-9)

    def test_handle_grasps_pinch_the_outer_bar_or_the_upper_part(self):
        for mug in MUGS:
            outer, upper = mug.grasp_options('handle')
            low, high = mug.handle_band()
            pad_low, pad_high = pads(outer)
            self.assertGreaterEqual(pad_low, low-1e-12)
            self.assertLessEqual(pad_high, high+1e-12)
            self.assertAlmostEqual(outer.position[0], mug.outer_diameter_m/2+mug.handle_reach_m+mug.handle_bar_m/2)
            self.assertLess(outer.preference, upper.preference)
            self.assertGreater(upper.position[2], outer.position[2])
            self.assertTrue(mug.outer_diameter_m/2 < upper.position[0] < outer.position[0])
            width = mug.handle_width_m if mug.handle_style == 'd' else mug.handle_bar_m
            for option in (outer, upper):
                self.assertEqual(option.closing, (0., 1., 0.))
                self.assertAlmostEqual(option.width_m, width)
                self.assertTrue(option.geom.startswith('handle_'))
        self.assertEqual(Tumbler().grasp_options('handle'), [])
        self.assertEqual(Mug().grasp_options('bottom'), [])


class ObjectSceneSamplingTests(unittest.TestCase):
    def test_scenes_are_reproducible_on_the_table_and_obstacles_keep_out(self):
        counts = [0, 0, 0]
        for category in ('mug', 'tumbler'):
            for index in range(40):
                scene = sample_object_scene(f'test/{category}/{index}', category, 'check')
                self.assertEqual(scene, sample_object_scene(f'test/{category}/{index}', category, 'check'))
                self.assertEqual(scene.family, scene.target.family)
                corners = object_corners(scene.target, *scene.target_world_xy(), scene.yaw_deg)
                self.assertTrue(_on_table(corners, scene.layout))
                self.assertTrue(_View(scene.layout, scene.camera_jitter).contains(_lift(corners, scene.layout)))
                counts[len(scene.obstacles)] += 1
                for obstacle in scene.obstacles:
                    clearance = object_keep_out_clearance(scene.target, (scene.x_from_base_m, scene.y_m), scene.yaw_deg,
                                                          (obstacle.x_from_base_m, obstacle.y_m), obstacle.half_size_m)
                    self.assertGreaterEqual(clearance, OBJECT_KEEP_OUT_M)
        self.assertTrue(all(count >= 15 for count in counts))       # about a third each
        self.assertNotEqual(LAB_BASE_XY, None)

    def test_keep_out_is_measured_from_the_footprint(self):
        mug = Mug(handle_reach_m=.03)
        low, high = mug.bounds()
        beside_handle = (high[0]+.06, 0.)                              # 6 cm past the handle along +x
        self.assertAlmostEqual(object_keep_out_clearance(mug, (0., 0.), 0., beside_handle, (.0, .0, .02)), .06)
        self.assertGreater(object_keep_out_clearance(mug, (0., 0.), 90., beside_handle, (.0, .0, .02)), .06)  # handle turned away
        self.assertLess(object_keep_out_clearance(mug, (0., 0.), 0., (0., 0.), (.02, .02, .02)), 0.)


if __name__ == '__main__':
    unittest.main()
