"""Grasp options of the parametric objects and the object scene sampler (NumPy only)."""
import math
import unittest

import numpy as np

from robolab.lab_sampling import (OBJECT_KEEP_OUT_M, _View, _lift, _on_table, object_corners, object_keep_out_clearance,
                                  sample_object_scene)
from robolab.lab_scene import LAB_BASE_XY
from robolab.objects import Bottle, Dumbbell, Flashlight, FryingPan, Hammer, Mug, Saucepan, SprayCan, Tumbler
from robolab.objects.base import (FINGER_HALF_WIDTH_M, FINGERTIP_BELOW_SITE_M, HAND_ABOVE_SITE_M, HAND_GAP_M,
                                  PAD_ABOVE_SITE_M, PAD_BELOW_SITE_M, PAD_CENTRE_ABOVE_SITE_M, PAD_HALF_WIDTH_M,
                                  PAD_MARGIN_M, TABLE_GAP_M)
from robolab.objects.cup import RIM_HEIGHT_M, RIM_OUTWARD_M, RIM_PAD_CENTRE_BELOW_TOP_M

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


def tipped_z(x, z, pivot_x, pitch):
    """Height above the table of object point (x, z) once tipped by `pitch` (far end down) about pivot_x."""
    return z*math.cos(pitch)-(x-pivot_x)*math.sin(pitch)


class A3GraspTests(unittest.TestCase):
    """Bottles, hammers, frying pans and flashlights (design 3.4.1, A3b)."""
    GAP = .005 - 1e-9                     # fingers to a wider neighbouring part

    def check_common(self, option, part, closing, width):
        self.assertEqual(option.part, part)
        self.assertEqual(tuple(option.closing), closing)
        self.assertAlmostEqual(option.width_m, width)

    def test_bottles_ask_the_cap_and_the_neck(self):
        for i in range(100):
            bottle = Bottle.sample(f'bottle/{i}')
            self.assertEqual(bottle.part_table().askable_types(), ('cap', 'neck'))
            self.assertEqual(bottle.grasp_options('body'), [])
            self.assertLessEqual(bottle.cap_extra_m, .002)           # overhang <= 1 mm: the fingers clear it
            _, foot, cap_bottom = bottle.levels()
            caps, necks = bottle.grasp_options('cap'), bottle.grasp_options('neck')
            self.assertEqual((len(caps), len(necks)), (6, 6))
            directions = {round(math.degrees(math.atan2(o.closing[1], o.closing[0]))) for o in caps}
            self.assertEqual(directions, {0, 30, 60, 90, 120, 150})
            for option in caps:
                self.check_common(option, 'cap', option.closing, bottle.neck_diameter_m+bottle.cap_extra_m)
                low, high = pads(option)
                self.assertTrue(cap_bottom+PAD_MARGIN_M-1e-12 <= low and high <= bottle.height_m-PAD_MARGIN_M+1e-12)
            for option in necks:
                self.check_common(option, 'neck', option.closing, bottle.neck_diameter_m)
                low, high = pads(option)
                self.assertTrue(foot+PAD_MARGIN_M-1e-12 <= low and high <= cap_bottom-PAD_MARGIN_M+1e-12)
                self.assertGreaterEqual(option.position[2]-FINGERTIP_BELOW_SITE_M, foot+.003-1e-12)

    def test_hammers(self):
        for i in range(100):
            hammer = Hammer.sample(f'hammer/{i}')
            start, end = hammer.handle_span()
            axis, across, pitch = hammer.head_height_m/2, hammer.handle_across_m, hammer.rest_pitch()
            com = hammer.centre_of_mass()[0]
            handles = hammer.grasp_options('handle')
            self.assertTrue(handles)
            distances = [abs(option.position[0]-com) for option in handles]
            self.assertEqual(distances, sorted(distances))            # nearest the centre of mass first
            self.assertEqual([option.preference for option in handles], sorted(option.preference for option in handles))
            for option in handles:
                x, _, z = option.position
                self.check_common(option, 'handle', (0., 1., 0.), across)
                self.assertGreaterEqual(x-FINGER_HALF_WIDTH_M-start, self.GAP)            # clear of the head
                self.assertLessEqual(x+PAD_HALF_WIDTH_M+PAD_MARGIN_M, end+1e-12)
                low, high = pads(option)
                self.assertTrue(axis-across/2 <= low and high <= axis+across/2)
                self.assertGreaterEqual(tipped_z(x, z, start, pitch)-FINGERTIP_BELOW_SITE_M, TABLE_GAP_M-1e-9)
            heads = hammer.grasp_options('head')
            self.assertTrue(2 <= len(heads) <= 6 and len(heads) % 2 == 0)
            for first, second in zip(heads[::2], heads[1::2]):               # mirrored pairs, nearest the handle first
                self.assertAlmostEqual(first.position[1], -second.position[1])
                self.assertEqual(first.preference, second.preference)
            sides = [abs(option.position[1]) for option in heads]
            self.assertEqual(sides, sorted(sides))
            self.assertAlmostEqual(sides[0], across/2+FINGER_HALF_WIDTH_M+.005)
            for option in heads:
                y = abs(option.position[1])
                self.check_common(option, 'head', (1., 0., 0.), hammer.head_width_m)
                self.assertGreaterEqual(y-FINGER_HALF_WIDTH_M-across/2, self.GAP)          # beside the handle
                self.assertLessEqual(y+PAD_HALF_WIDTH_M+PAD_MARGIN_M, hammer.head_length_m/2+1e-12)
                low, high = pads(option)
                self.assertTrue(0. <= low and high <= hammer.head_height_m)
                self.assertGreaterEqual(option.position[2]-FINGERTIP_BELOW_SITE_M, TABLE_GAP_M-1e-12)

    def test_frying_pans(self):
        for i in range(100):
            pan = FryingPan.sample(f'frying_pan/{i}')
            (x0, z0), (dx, dz) = pan.handle_axis()
            options = pan.grasp_options('handle')
            self.assertTrue(options)
            self.assertEqual(pan.grasp_options('pan'), [])
            xs = [option.position[0] for option in options]
            self.assertEqual(xs, sorted(xs))                               # nearest the pan first
            for option in options:
                x, _, z = option.position
                self.check_common(option, 'handle', (0., 1., 0.), pan.handle_width_m)
                self.assertGreaterEqual(x-FINGER_HALF_WIDTH_M-pan.diameter_m/2, self.GAP)  # outside the wall
                s_along = (x-x0)/dx
                self.assertLessEqual(s_along+(PAD_HALF_WIDTH_M+PAD_MARGIN_M)/dx, pan.handle_length_m+1e-12)
                centre, half = z0+dz*s_along, pan.handle_height_m/2/dx-PAD_HALF_WIDTH_M*dz/dx
                low, high = pads(option)
                self.assertTrue(centre-half-1e-12 <= low and high <= centre+half+1e-12)
                self.assertGreaterEqual(z-FINGERTIP_BELOW_SITE_M, TABLE_GAP_M-1e-12)

    def test_flashlights(self):
        for i in range(100):
            light = Flashlight.sample(f'flashlight/{i}')
            pivot, tail, pitch = light.head_length_m, light.tail_x(), light.rest_pitch()
            axis = light.head_across_m/2
            self.assertGreater(pitch, 0.)                                  # rests tipped onto its tail
            heads = light.grasp_options('head')
            self.assertAlmostEqual(heads[0].position[0], light.head_length_m/2)       # the middle first
            self.assertEqual(heads[0].preference, 0.)
            for head in heads:
                self.check_common(head, 'head', (0., 1., 0.), light.head_across_m)
                self.assertTrue(PAD_HALF_WIDTH_M+PAD_MARGIN_M-1e-12 <= head.position[0]
                                <= light.head_length_m-PAD_HALF_WIDTH_M-PAD_MARGIN_M+1e-12)
            com = light.centre_of_mass()[0]
            tubes = light.grasp_options('handle')
            self.assertTrue(tubes)
            distances = [abs(option.position[0]-com) for option in tubes]
            self.assertEqual(distances, sorted(distances))
            for option in tubes:
                x, _, z = option.position
                self.check_common(option, 'handle', (0., 1., 0.), light.body_across_m)
                self.assertGreaterEqual(x-FINGER_HALF_WIDTH_M-pivot, self.GAP)             # clear of the head
                self.assertLessEqual(x+PAD_HALF_WIDTH_M+PAD_MARGIN_M, tail+1e-12)
                low, high = pads(option)
                self.assertTrue(axis-light.body_across_m/2 <= low and high <= axis+light.body_across_m/2)
            for option in tubes+heads:
                x, _, z = option.position
                self.assertGreaterEqual(tipped_z(x, z, pivot, pitch)-FINGERTIP_BELOW_SITE_M, TABLE_GAP_M-1e-9)

    def test_tipping(self):
        self.assertEqual(Hammer(head_height_m=.032, handle_across_m=.032).rest_pitch(), 0.)   # handle on the table
        light = Flashlight(head_across_m=.052, body_across_m=.032)
        gap, run = .010, light.tail_x()-light.head_length_m
        self.assertAlmostEqual(light.rest_pitch(), math.atan2(gap, run))


class A4GraspTests(unittest.TestCase):
    """The held-out categories (design 3.4.1, A4b): spray can, saucepan, dumbbell."""

    def test_spray_cans(self):
        for i in range(100):
            can = SprayCan.sample(f'spray_can/{i}')
            top = can.body_top()
            caps, bodies = can.grasp_options('cap'), can.grasp_options('body')
            self.assertEqual((len(caps), len(bodies)), (6, 6))
            for option in caps+bodies:
                self.assertEqual(option.closing[2], 0.)
                remainder = math.degrees(math.atan2(option.closing[1], option.closing[0])) % 15
                self.assertLess(min(remainder, 15-remainder), 1e-6)       # closing on two flat wall faces
            for option in caps:
                low, high = pads(option)
                self.assertTrue(top+PAD_MARGIN_M-1e-12 <= low and high <= can.height_m-PAD_MARGIN_M+1e-12)
                self.assertGreaterEqual(option.position[2]-FINGERTIP_BELOW_SITE_M, top+.003-1e-12)  # above the can
                self.assertAlmostEqual(option.width_m, can.diameter_m-2*can.cap_inset_m)
            for option in bodies:
                low, high = pads(option)
                self.assertTrue(PAD_MARGIN_M-1e-12 <= low and high <= top-PAD_MARGIN_M+1e-12)
                self.assertGreaterEqual(option.position[2]-FINGERTIP_BELOW_SITE_M, TABLE_GAP_M-1e-12)
                self.assertLessEqual(can.height_m, option.position[2]+HAND_ABOVE_SITE_M-HAND_GAP_M+1e-12)  # under the hand
                self.assertAlmostEqual(option.width_m, can.diameter_m)
        short = SprayCan(height_m=.120, cap_height_m=.035)                # shorter than any sampled can
        pad_centre = short.grasp_options('body')[0].position[2]+PAD_CENTRE_ABOVE_SITE_M
        self.assertAlmostEqual(pad_centre, short.centre_of_mass()[2])     # held at its centre of mass
        can = SprayCan(height_m=.140, cap_height_m=.035)                  # the shortest sampled: as low as the hand allows
        self.assertAlmostEqual(can.grasp_options('body')[0].position[2], can.height_m-HAND_ABOVE_SITE_M+HAND_GAP_M)
        self.assertGreater(can.grasp_options('body')[0].position[2]+PAD_CENTRE_ABOVE_SITE_M, can.centre_of_mass()[2])

    def test_saucepans_use_the_frying_pan_grasps(self):
        for i in range(100):
            pan = Saucepan.sample(f'saucepan/{i}')
            options = pan.grasp_options('handle')
            self.assertEqual(len(options), 5)
            (x0, z0), (dx, dz) = pan.handle_axis()
            radius = pan.diameter_m/2
            self.assertGreaterEqual(options[0].position[0]-FINGER_HALF_WIDTH_M-radius, .005-1e-9)   # clear of the wall
            for option in options:
                x, _, z = option.position
                centre = z0+dz*(x-x0)/dx
                low, high = pads(option)
                self.assertTrue(centre-pan.handle_height_m/2 <= low and high <= centre+pan.handle_height_m/2)
                self.assertEqual(tuple(option.closing), (0., 1., 0.))
            self.assertEqual(pan.grasp_options('pan'), [])

    def test_dumbbells(self):
        for i in range(100):
            bell = Dumbbell.sample(f'dumbbell/{i}')
            options = bell.grasp_options('handle')
            self.assertTrue(5 <= len(options) <= 7 and len(options) % 2 == 1)
            self.assertEqual(options[0].position[0], 0.)                  # the middle first
            axis = bell.weight_across_m/2
            for option in options:
                x, _, z = option.position
                self.assertGreaterEqual(bell.grip_length_m/2-abs(x)-FINGER_HALF_WIDTH_M, .005-1e-9)  # clear of the weights
                low, high = pads(option)
                self.assertTrue(axis-bell.grip_across_m/2 <= low and high <= axis+bell.grip_across_m/2)
                self.assertGreaterEqual(z-FINGERTIP_BELOW_SITE_M, TABLE_GAP_M)
                self.assertGreater(z+HAND_ABOVE_SITE_M, bell.weight_across_m)        # the hand passes over the weights
                self.assertEqual(tuple(option.closing), (0., 1., 0.))
            self.assertEqual([o.preference for o in options], sorted(o.preference for o in options))
            self.assertEqual(bell.grasp_options('weights'), [])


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

    def test_held_out_categories_fit_on_the_table(self):
        for category in ('spray_can', 'saucepan', 'dumbbell'):
            for index in range(15):
                scene = sample_object_scene(f'test/{category}/{index}', category, 'check')
                corners = object_corners(scene.target, *scene.target_world_xy(), scene.yaw_deg)
                self.assertTrue(_on_table(corners, scene.layout))
                self.assertTrue(_View(scene.layout, scene.camera_jitter).contains(_lift(corners, scene.layout)))

    def test_keep_out_is_measured_from_the_footprint(self):
        mug = Mug(handle_reach_m=.03)
        low, high = mug.bounds()
        beside_handle = (high[0]+.06, 0.)                              # 6 cm past the handle along +x
        self.assertAlmostEqual(object_keep_out_clearance(mug, (0., 0.), 0., beside_handle, (.0, .0, .02)), .06)
        self.assertGreater(object_keep_out_clearance(mug, (0., 0.), 90., beside_handle, (.0, .0, .02)), .06)  # handle turned away
        self.assertLess(object_keep_out_clearance(mug, (0., 0.), 0., (0., 0.), (.02, .02, .02)), 0.)


if __name__ == '__main__':
    unittest.main()
