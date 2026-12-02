"""Lab scene sampling and padded camera intrinsics (NumPy only; no simulator)."""
from collections import Counter
from dataclasses import asdict
import json
import math
import unittest

import numpy as np

from robolab.images import RENDER_SIZE, content_box, padded_geometry, padded_intrinsics, render_intrinsics
from robolab.lab_sampling import (FAR_CORNER_CUT_M, OBSTACLE_DISTANCE_M, OBSTACLE_HALF_SIZE_M, TARGET_X_FROM_BASE_M,
                                  TARGET_Y_M, SamplingSettings, sample_lab_scene, scene_report)
from robolab.lab_scene import (CameraJitter, external_camera_pose, jitter_camera, world_to_image,
                               wrist_camera_pose_in_hand)
from robolab.p4_dataset import OBSTACLE_CLEARANCE_M
from robolab.p4_pilot_scene import FAMILIES

SCENES = [sample_lab_scene(f'{family}/train/{index}', family, 'train')
          for family in FAMILIES for index in range(120)]


class PaddedImageGeometryTests(unittest.TestCase):
    def test_render_and_d455_sizes_pad_the_same_way(self):
        self.assertEqual(padded_geometry(*RENDER_SIZE), (224, 140, 0, 42))
        self.assertEqual(padded_geometry(1280, 800), (224, 140, 0, 42))
        self.assertEqual(content_box(*RENDER_SIZE), (0, 42, 224, 182))
        np.testing.assert_allclose(padded_intrinsics(65., 640, 400), padded_intrinsics(65., 1280, 800), atol=1e-12)

    def test_padded_intrinsics_scale_the_render_and_keep_the_centre(self):
        fovy = 63.7889
        padded = padded_intrinsics(fovy, *RENDER_SIZE)
        render = render_intrinsics(fovy, *RENDER_SIZE)
        self.assertAlmostEqual(padded[0, 0], render[0, 0]*.35)
        self.assertAlmostEqual(padded[1, 1], 70/math.tan(math.radians(fovy)/2))
        self.assertEqual((padded[0, 2], padded[1, 2]), (111.5, 111.5))
        # The rendered image's top and bottom pixel edges land on the padding boundary.
        top_edge = (-.5+.5)*.35-.5+42
        self.assertAlmostEqual(top_edge, 41.5)
        self.assertAlmostEqual((399.5+.5)*.35-.5+42, 181.5)

    def test_projection_puts_the_aim_point_at_the_centre(self):
        position, xyaxes, forward = external_camera_pose()
        k = padded_intrinsics(65.0309, *RENDER_SIZE)
        target = position+2.*forward
        uv, depth = world_to_image([target], position, xyaxes, forward, k)
        np.testing.assert_allclose(uv[0], [111.5, 111.5], atol=1e-9)
        self.assertAlmostEqual(depth[0], 2.)

    def test_camera_jitter_moves_and_turns_in_the_camera_frame(self):
        position, xyaxes, forward = external_camera_pose()
        moved, axes, ahead = jitter_camera(position, xyaxes, forward, (.01, 0., 0.), (0., 0., 0.))
        np.testing.assert_allclose(moved-position, .01*np.asarray(xyaxes[:3]), atol=1e-12)
        np.testing.assert_array_equal(axes, xyaxes)
        _, axes, ahead = jitter_camera(position, xyaxes, forward, (0., 0., 0.), (0., 1., 0.))
        self.assertAlmostEqual(math.degrees(math.acos(np.clip(ahead @ forward, -1, 1))), 1., places=9)
        self.assertAlmostEqual(np.asarray(axes[3:]) @ np.asarray(xyaxes[3:]), 1., places=12)   # turned about up
        nominal = wrist_camera_pose_in_hand()
        for left, right in zip(nominal, wrist_camera_pose_in_hand(CameraJitter())):
            np.testing.assert_array_equal(left, right)


class LabSamplingTests(unittest.TestCase):
    def test_same_key_same_scene_and_keys_differ(self):
        again = sample_lab_scene('box_step/train/7', 'box_step', 'train')
        self.assertEqual(again, SCENES[7])
        self.assertNotEqual(SCENES[7], SCENES[8])
        json.dumps(asdict(again))      # JSON-ready for manifests and results

    def test_every_scene_satisfies_the_placement_rules(self):
        for scene in SCENES:
            with self.subTest(scene=scene.scene_id):
                report = scene_report(scene)
                self.assertTrue(TARGET_X_FROM_BASE_M[0] <= scene.x_from_base_m <= TARGET_X_FROM_BASE_M[1])
                self.assertTrue(TARGET_Y_M[0] <= scene.y_m <= TARGET_Y_M[1])
                self.assertGreaterEqual(report['far_corner_distance_m'], FAR_CORNER_CUT_M)
                self.assertTrue(report['target_on_table'] and report['target_in_view'])
                self.assertLessEqual(len(scene.obstacles), 2)
                for obstacle, row in zip(scene.obstacles, report['obstacles']):
                    self.assertTrue(OBSTACLE_DISTANCE_M[0]-1e-4 <= row['distance_m'] <= OBSTACLE_DISTANCE_M[1]+1e-4)
                    self.assertGreaterEqual(row['clearance_m'], OBSTACLE_CLEARANCE_M-1e-4)
                    self.assertTrue(row['on_table'] and row['in_view'])
                    for value, (low, high) in zip(obstacle.half_size_m, OBSTACLE_HALF_SIZE_M):
                        self.assertTrue(low <= value <= high)
                if len(scene.obstacles) == 2:
                    a, b = scene.obstacles
                    gap = math.hypot(a.x_from_base_m-b.x_from_base_m, a.y_m-b.y_m)
                    self.assertGreater(gap, math.hypot(*a.half_size_m[:2])+math.hypot(*b.half_size_m[:2]))
                self.assertTrue(all(abs(v) <= .02 for v in scene.start_offset_m) and abs(scene.start_yaw_deg) <= 10.)
                jitter = scene.camera_jitter
                self.assertTrue(all(abs(v) <= .01 for v in jitter.external_offset_m)
                                and all(abs(v) <= .003 for v in jitter.wrist_offset_m)
                                and all(abs(v) <= 1. for v in jitter.external_rotation_deg+jitter.wrist_rotation_deg))

    def test_obstacle_counts_follow_the_weights(self):
        counts = Counter(len(scene.obstacles) for scene in SCENES)
        for number in (0, 1, 2):
            self.assertAlmostEqual(counts[number]/len(SCENES), 1/3, delta=.08)
        none = sample_lab_scene('box_step/train/0', 'box_step', 'train',
                                settings=SamplingSettings(obstacle_count_weights=(1., 0., 0.)))
        self.assertEqual(none.obstacles, ())
        two = sample_lab_scene('box_step/train/0', 'box_step', 'train',
                               settings=SamplingSettings(obstacle_count_weights=(0., 0., 1.)))
        self.assertEqual(len(two.obstacles), 2)
        with self.assertRaises(ValueError):
            sample_lab_scene('box_step/train/0', 'box_step', 'train', settings=SamplingSettings((.5, .5, .5)))

    def test_targets_cover_the_table(self):
        xs = [scene.x_from_base_m for scene in SCENES]
        ys = [scene.y_m for scene in SCENES]
        self.assertLess(min(xs), .35)
        self.assertGreater(max(xs), .65)
        self.assertLess(min(ys), -.30)
        self.assertGreater(max(ys), .30)

    def test_camera_jitter_is_on_by_default_per_camera_and_can_be_switched_off(self):
        jitters = [scene.camera_jitter for scene in SCENES]
        self.assertTrue(all(jitter != CameraJitter() for jitter in jitters))
        largest = {name: max(abs(v) for jitter in jitters for v in getattr(jitter, name))
                   for name in ('external_offset_m', 'external_rotation_deg', 'wrist_offset_m', 'wrist_rotation_deg')}
        self.assertGreater(largest['external_offset_m'], .009)        # the draws use their whole range
        self.assertLessEqual(largest['external_offset_m'], .01)
        self.assertGreater(largest['wrist_offset_m'], .0027)
        self.assertLessEqual(largest['wrist_offset_m'], .003)
        self.assertLessEqual(max(largest['external_rotation_deg'], largest['wrist_rotation_deg']), 1.)
        nominal = sample_lab_scene('box_step/train/3', 'box_step', 'train', settings=SamplingSettings(camera_jitter=False))
        self.assertEqual(nominal.camera_jitter, CameraJitter())
        self.assertTrue(scene_report(nominal)['target_in_view'] and scene_report(SCENES[3])['target_in_view'])


if __name__ == '__main__':
    unittest.main()
