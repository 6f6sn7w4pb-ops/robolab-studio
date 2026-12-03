"""Object scenes in the installed simulator: install, part table against the model, rest, description round trip."""
from dataclasses import asdict
import unittest

try:
    from robolab.engine import Engine
except ImportError as error:        # lightweight environments without the simulator
    raise unittest.SkipTest('needs the simulation backend') from error

from dataclasses import dataclass
import tempfile
from pathlib import Path

import numpy as np

from robolab.grasp_teacher import Checker, GraspTeacherPolicy, grasp_rotation
from robolab.lab_dataset import plan_cases
from robolab.lab_scene import HAND_COLLISION_GEOM, LabObjectScene, LabObstacle, scene_from_description
import math

from robolab.objects import OBJECT_BODY, Flashlight, Hammer, Mug, Tumbler
from robolab.objects.rest import rest_check
from robolab.p5_eval import run_eval_episode
from robolab.p5_variation import load_eval_scene


@dataclass(frozen=True)
class ObjectCase:
    case_id: str
    scene: object
    part: str
    instruction_en: str = 'Grasp the body of the cup and lift it.'
    split: str = 'check'

    def describe(self):
        return dict(case_id=self.case_id, split=self.split, part=self.part)


class ObjectSceneSimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_centre_of_mass_and_tipping_match_the_simulator(self):
        """The grasp heights of lying objects allow for the tilt they settle at (A3b)."""
        for target in (Flashlight.sample('flashlight/0'), Flashlight.sample('flashlight/5'), Hammer.sample('hammer/1')):
            with self.subTest(target=target.describe()):
                scene = LabObjectScene(f'{target.category}/tilt', target.category, 'sim', 'check', target, .5, .1, 30.)
                osc, _ = load_eval_scene(self.engine, scene)
                body = self.engine.model.body(OBJECT_BODY).id
                np.testing.assert_allclose(self.engine.model.body_ipos[body], target.centre_of_mass(), atol=1e-9)
                self.assertTrue(rest_check(self.engine, osc)['at_rest'])
                rotation = self.engine.data.xmat[body].reshape(3, 3)
                pitch = math.asin(np.clip(-rotation[2, 0], -1., 1.))          # the object's x axis dipping
                self.assertAlmostEqual(math.degrees(pitch), math.degrees(target.rest_pitch()), delta=.4)

    def test_object_grasps_wait_for_the_gripper_before_closing(self):
        """Near the robot the wrist is near its singularity and the gripper lags; the teacher waits for it (A3b)."""
        from robolab.lab_sampling import sample_object_scene
        key = 'teacher/bottle/neck/38'                     # 0.34 m from the base: it drifted 23 mm and failed
        scene = sample_object_scene(key, 'bottle', 'check')
        case = ObjectCase(key.replace('/', '-'), scene, 'neck', 'Grasp the neck of the bottle and lift it.')
        policy = GraspTeacherPolicy()
        with tempfile.TemporaryDirectory() as scratch:
            result = run_eval_episode(self.engine, case, policy, Path(scratch)/'episode', keyframe_every=0,
                                      parts=scene.part_table)
        wait = result['policy']['plan']['arrival_wait']
        self.assertTrue(result['metrics']['success'], result['metrics'])
        self.assertGreater(wait['waited_ticks'], 0)
        self.assertEqual(sum(name == 'arrival_wait' for name, _ in policy.log), wait['waited_ticks'])

    def test_spray_can_body_grasps_leave_the_hand_clear_of_the_cap(self):
        """A tall can stands between the fingers up to the hand; with only the checker's 5 mm under the hand every
        body grasp was refused (A4b)."""
        from robolab.lab_sampling import sample_object_scene
        key = 'teacher/spray_can/body/5'
        scene = sample_object_scene(key, 'spray_can', 'check')
        case = ObjectCase(key.replace('/', '-'), scene, 'body', 'Grasp the body of the spray can and lift it.')
        with tempfile.TemporaryDirectory() as scratch:
            result = run_eval_episode(self.engine, case, GraspTeacherPolicy(), Path(scratch)/'episode',
                                      keyframe_every=0, parts=scene.part_table)
        self.assertNotIn('planning_failure', result['policy'])
        self.assertTrue(result['metrics']['success'], result['metrics'])     # the body held, nothing else

    def test_mug_and_tumbler_rest_where_they_are_put(self):
        for target in (Mug.sample('mug/3'), Mug.sample('mug/0'), Tumbler.sample('tumbler/2')):
            with self.subTest(target=target.describe()):
                scene = LabObjectScene(f'{target.category}/sim', target.category, 'sim', 'check', target, .55, -.12,
                                       135.)
                osc, variant = load_eval_scene(self.engine, scene)
                model = self.engine.model
                scene.part_table.check_model(model)
                self.assertEqual(variant['anti_roll'], False)
                self.assertEqual(self.engine.contact_sampler.profile.target_body, OBJECT_BODY)
                result = rest_check(self.engine, osc)
                self.assertTrue(result['at_rest'], result)
                self.assertAlmostEqual(result['settled_z_m'], scene.layout.object_table_height, delta=2e-5)
                x, y = scene.target_world_xy()
                position = self.engine.data.xpos[model.body(OBJECT_BODY).id]
                self.assertAlmostEqual(position[0], x, delta=1e-4)
                self.assertAlmostEqual(position[1], y, delta=1e-4)

    def test_description_round_trip_rebuilds_the_same_model(self):
        scene = LabObjectScene('mug/round_trip', 'mug', 'sim', 'check', Mug.sample('mug/5'), .48, .2, 30.,
                               obstacles=(LabObstacle(.42, .05, 15., (.02, .02, .03)),))
        again = scene_from_description(asdict(scene))
        self.assertEqual(again, scene)
        load_eval_scene(self.engine, scene)
        first = self.engine.base_xml
        load_eval_scene(self.engine, again)
        self.assertEqual(self.engine.base_xml, first)
        self.assertEqual(len(scene.obstacle_bodies), 1)

    def test_the_hand_collides_as_three_boxes_in_object_scenes_only(self):
        bar_scene = next(case.scene for case in plan_cases('smoke')[0])
        load_eval_scene(self.engine, bar_scene)
        model = self.engine.model
        self.assertTrue(model.geom_contype[model.geom(HAND_COLLISION_GEOM).id])
        self.assertEqual([model.geom(i).name for i in range(model.ngeom)
                          if model.geom(i).name.startswith(HAND_COLLISION_GEOM+'_')], [])
        load_eval_scene(self.engine, LabObjectScene('mug/hand', 'mug', 'sim', 'check', Mug(), .6, -.2, 0.))
        model, data, robot = self.engine.model, self.engine.data, self.engine.robot
        self.assertEqual(int(model.geom_contype[model.geom(HAND_COLLISION_GEOM).id]), 0)
        checker = Checker(model, data, robot, OBJECT_BODY)
        site = np.array([-.1, 0., 1.05])
        checker.place(site, grasp_rotation((1., 0., 0.)), data.qpos[robot.qadr].copy())
        lowest = {}
        for name in ('left', 'middle', 'right'):
            geom = checker.model.geom(f'{HAND_COLLISION_GEOM}_{name}').id
            self.assertTrue(checker.model.geom_contype[geom])
            half = np.abs(checker.data.geom_xmat[geom].reshape(3, 3)) @ checker.model.geom_size[geom]
            lowest[name] = checker.data.geom_xpos[geom][2]-half[2]-site[2]
        self.assertGreater(lowest['middle'], .085)                 # between the fingers the hand is high up
        self.assertLess(max(lowest['left'], lowest['right']), .035)

    def test_the_teacher_lifts_the_tallest_tumbler_by_its_body(self):
        target = Tumbler(outer_diameter_m=.07, height_m=.12)
        scene = LabObjectScene('tumbler/tall', 'tumbler', 'straight', 'check', target, .52, .1, 20.)
        with tempfile.TemporaryDirectory() as folder:
            result = run_eval_episode(self.engine, ObjectCase('tumbler-tall', scene, 'body'), GraspTeacherPolicy(),
                                      Path(folder)/'episode', keyframe_every=0, parts=scene.part_table)
        self.assertTrue(result['metrics']['success'], result['metrics']['failure_reasons'])
        self.assertEqual(result['metrics']['arm_environment_ticks'], 0)
        self.assertEqual(result['policy']['plan']['candidate']['part'], 'body')


if __name__ == '__main__':
    unittest.main()
