"""Lab scenes in the installed simulator: layout, start pose, cameras, padded images (MuJoCo + LIBERO)."""
from dataclasses import replace
import unittest
import xml.etree.ElementTree as ET

import numpy as np

try:
    import mujoco
    from robolab.engine import Engine
except ImportError as error:        # lightweight environments without the simulator
    raise unittest.SkipTest('needs the simulation backend') from error

from robolab.images import PROFILE_D455, RENDER_SIZE, content_box
from robolab.lab_sampling import SamplingSettings, sample_lab_scene
from robolab.lab_scene import (D455_UNITS, EXTERNAL_CAMERA_NAME, LAB_BASE_XY, OBJECT_TABLE_SURFACE, OBJECT_TABLE_TOP,
                               WRIST_CAMERA_NAME, CameraJitter, LabLayout, _axis_rotation, external_camera_pose,
                               wrist_camera_pose_in_hand)
from robolab.p4_osc import SyntheticOsc
from robolab.p4_parts import TARGET

MARKER = 'test_marker'


def marker_hook(position, radius=.012):
    def hook(scene, xml_text):
        root = ET.fromstring(xml_text)
        ET.SubElement(root.find('worldbody'), 'geom', name=MARKER, type='sphere', size=f'{radius}',
                      pos=' '.join(f'{v:.6f}' for v in position), rgba='1 0 0 1', contype='0', conaffinity='0',
                      group='1')
        return ET.tostring(root, encoding='unicode')
    return hook


def project(calibration, point):
    transform = np.asarray(calibration['T_world_camera'])
    local = transform[:3, :3].T @ (np.asarray(point)-transform[:3, 3])
    return (np.asarray(calibration['K']) @ local)[:2]/local[2]


class LabSceneSimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def install(self, scene, xml_hook=None):
        self.engine.load_task(seed=0, init_index=0)
        scene.install(self.engine, xml_hook=xml_hook)
        return self.engine

    def site_pose(self):
        engine = self.engine
        return (engine.data.site_xpos[engine.robot.site].copy(),
                engine.data.site_xmat[engine.robot.site].reshape(3, 3).copy())

    def test_layout_cameras_and_start_pose(self):
        scene = sample_lab_scene('cylinder_step/train/4', 'cylinder_step', 'train',
                                 settings=SamplingSettings(obstacle_count_weights=(0., 0., 1.)))
        self.install(replace(scene, start_offset_m=(0., 0., 0.), start_yaw_deg=0.))
        nominal_position, nominal_rotation = self.site_pose()
        engine = self.install(scene)
        model, data = engine.model, engine.data
        position, rotation = self.site_pose()
        np.testing.assert_allclose(position-nominal_position, scene.start_offset_m, atol=1e-6)
        np.testing.assert_allclose(rotation, _axis_rotation((0., 0., 1.), scene.start_yaw_deg) @ nominal_rotation,
                                   atol=1e-6)
        joints = data.qpos[engine.robot.qadr]
        self.assertTrue(np.all(joints >= engine.robot.limits[:, 0]) and np.all(joints <= engine.robot.limits[:, 1]))
        np.testing.assert_array_equal(engine.robot.targets, joints)
        self.assertEqual(engine.image_profile, PROFILE_D455)

        layout = LabLayout()
        self.assertAlmostEqual(data.xpos[model.body('robot0_base').id][2], layout.robot_table_height)
        top = model.geom(OBJECT_TABLE_TOP)
        self.assertAlmostEqual(data.geom_xpos[top.id][2]+model.geom_size[top.id][2], layout.object_table_height)
        surface = model.geom(OBJECT_TABLE_SURFACE)
        self.assertEqual(model.geom_type[surface.id], mujoco.mjtGeom.mjGEOM_PLANE)
        self.assertAlmostEqual(data.geom_xpos[surface.id][2], layout.object_table_height)
        self.assertEqual((model.geom_contype[top.id], model.geom_conaffinity[top.id]), (0, 0))
        target = data.xpos[model.body(TARGET).id]
        np.testing.assert_allclose(target[:2], scene.target_world_xy(), atol=1e-9)
        self.assertEqual([model.body(name).id > 0 for name in scene.obstacle_bodies], [True, True])
        self.assertGreater(model.npair, 0)                 # anti-roll contacts for the cylinder family

        external = model.camera(EXTERNAL_CAMERA_NAME).id
        self.assertNotEqual(scene.camera_jitter, CameraJitter())          # decision 8: on in the data
        expected, _, _ = external_camera_pose(layout, LAB_BASE_XY, scene.camera_jitter)
        # The scene XML keeps 6 significant digits, so a jittered pose lands within about 5 um.
        np.testing.assert_allclose(data.cam_xpos[external], expected, atol=1e-5)
        lens, _, _ = wrist_camera_pose_in_hand(scene.camera_jitter)
        np.testing.assert_allclose(model.cam_pos[model.camera(WRIST_CAMERA_NAME).id], lens, atol=1e-6)
        self.assertAlmostEqual(model.cam_fovy[external], D455_UNITS['external']['fovy_deg'], places=3)
        self.assertAlmostEqual(model.cam_fovy[model.camera(WRIST_CAMERA_NAME).id], D455_UNITS['wrist']['fovy_deg'],
                               places=3)

        osc = SyntheticOsc(engine)
        start = data.xpos[model.body(TARGET).id].copy()
        for _ in range(12):                                # the 0.6 s settle phase with the arm still
            osc.step([0.]*6+[-1.])
        self.assertLess(np.linalg.norm(data.xpos[model.body(TARGET).id]-start), .001)

    def test_padded_images_and_calibration_agree(self):
        scene = sample_lab_scene('box_step/train/2', 'box_step', 'train',
                                 settings=SamplingSettings(obstacle_count_weights=(1., 0., 0.)))
        x, y = scene.target_world_xy()
        points = {EXTERNAL_CAMERA_NAME: (x, y, LabLayout().object_table_height+.15)}
        engine = self.install(scene)
        wrist = engine.model.camera(WRIST_CAMERA_NAME).id
        ahead = -engine.data.cam_xmat[wrist].reshape(3, 3)[:, 2]           # a MuJoCo camera looks along -z
        points[WRIST_CAMERA_NAME] = tuple(engine.data.cam_xpos[wrist]+.30*ahead+[0., .03, 0.])
        u0, v0, u1, v1 = content_box(*RENDER_SIZE)
        plain = engine.camera_rgb()
        for camera, point in points.items():
            with self.subTest(camera=camera):
                engine = self.install(scene, marker_hook(point))
                image = engine.camera_rgb()[camera]
                calibration = engine.camera_calibration()[camera]
                self.assertEqual(image.shape, (224, 224, 3))
                self.assertEqual(calibration['image_profile'], PROFILE_D455)
                self.assertTrue(np.all(image[:v0] == 0) and np.all(image[v1:] == 0))
                self.assertGreater(float(image[v0:v1].mean()), 20.)
                # The two renders differ only where the marker is.
                weight = np.abs(image.astype(float)-plain[camera].astype(float)).sum(axis=2)
                self.assertGreater(weight.sum(), 0., 'marker not visible')
                vs, us = np.nonzero(weight)
                centroid = np.array([np.average(us, weights=weight[vs, us]), np.average(vs, weights=weight[vs, us])])
                np.testing.assert_allclose(centroid, project(calibration, point), atol=.5)


if __name__ == '__main__':
    unittest.main()
