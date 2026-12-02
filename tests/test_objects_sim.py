"""Object scenes in the installed simulator: install, part table against the model, rest, description round trip."""
from dataclasses import asdict
import unittest

try:
    from robolab.engine import Engine
except ImportError as error:        # lightweight environments without the simulator
    raise unittest.SkipTest('needs the simulation backend') from error

from robolab.lab_scene import LabObjectScene, LabObstacle, scene_from_description
from robolab.objects import OBJECT_BODY, Mug, Tumbler
from robolab.objects.rest import rest_check
from robolab.p5_variation import load_eval_scene


class ObjectSceneSimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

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


if __name__ == '__main__':
    unittest.main()
