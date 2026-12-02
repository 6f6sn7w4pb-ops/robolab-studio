"""Generic rule teacher in the installed simulator: planning, a blocked part, repeatable episodes."""
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
import tempfile
import unittest

try:
    from robolab.engine import Engine
    from robolab.p4_osc import SyntheticOsc
except ImportError as error:        # lightweight environments without the simulator
    raise unittest.SkipTest('needs the simulation backend') from error

from robolab.grasp_teacher import MAX_TICKS, GraspTeacherPolicy, PlanningFailed, plan_grasp
from robolab.lab_sampling import sample_lab_scene
from robolab.lab_scene import LabObstacle
from robolab.p4_parts import INSTRUCTIONS, PART_TABLE
from robolab.p5_eval import run_eval_episode

BASE = sample_lab_scene('box_step/hard/0', 'box_step', 'hard')


def blocked_thin_end(scene, across_m=.055):
    """One obstacle beside the thin segment, where the open fingers pass."""
    yaw = math.radians(scene.yaw_deg)
    half = scene.bar.segment_length_m/2
    x = scene.x_from_base_m+math.cos(yaw)*half-math.sin(yaw)*across_m
    y = scene.y_m+math.sin(yaw)*half+math.cos(yaw)*across_m
    return replace(scene, obstacles=(LabObstacle(round(x, 4), round(y, 4), scene.yaw_deg, (.02, .02, .04)),))


@dataclass(frozen=True)
class Case:
    case_id: str
    scene: object
    part: str

    @property
    def split(self):
        return self.scene.split

    @property
    def instruction_en(self):
        return INSTRUCTIONS[self.part][0]

    @property
    def instruction_zh(self):
        return INSTRUCTIONS[self.part][1]

    def describe(self):
        return dict(case_id=self.case_id, scene=asdict(self.scene), part=self.part, split=self.split)


class GraspTeacherSimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def settled(self, scene):
        self.engine.load_task(seed=0, init_index=0)
        scene.install(self.engine)
        osc = SyntheticOsc(self.engine)
        for _ in range(12):
            osc.step([0.]*6+[-1.])
        return self.engine

    def test_plans_and_refuses_a_part_the_fingers_cannot_reach(self):
        engine = self.settled(BASE)
        plan = plan_grasp(engine, 'thin', PART_TABLE, key='plain')
        self.assertEqual(plan.candidate.part, 'thin')
        self.assertLessEqual(plan.ticks, MAX_TICKS)
        self.assertEqual(plan.describe(), plan_grasp(engine, 'thin', PART_TABLE, key='plain').describe())

        engine = self.settled(blocked_thin_end(BASE))
        with self.assertRaises(PlanningFailed) as failure:
            plan_grasp(engine, 'thin', PART_TABLE)
        self.assertIn('finger_obstacle', failure.exception.rejected)
        self.assertLessEqual(set(failure.exception.rejected), {'finger_obstacle', 'arm_obstacle', 'camera_obstacle',
                                                                'width'})
        self.assertEqual(plan_grasp(engine, 'thick', PART_TABLE).candidate.part, 'thick')

    def test_clearance_is_measured_and_not_only_penetration(self):
        # In the A0-4b collection this grasp let the hand scrape the robot table's edge. The open hand stands
        # about 11 mm from that edge; before the fix the check reported nothing (only penetration was seen).
        from robolab.grasp_teacher import Checker, grasp_rotation
        from robolab.lab_dataset import plan_cases
        cases, _ = plan_cases('a0')
        case = next(c for c in cases if c.case_id == 'stepped_bar-box_step-validation-2_thick')
        engine = self.settled(case.scene)
        checker = Checker(engine.model, engine.data, engine.robot, PART_TABLE.body)
        checker.place((-.277913, .304821, .765387), grasp_rotation((-.970717, .240228, 0.)),
                      engine.data.qpos[engine.robot.qadr].copy())
        hand, table = engine.model.geom('gripper0_hand_collision').id, engine.model.geom('lab_robot_table_top').id
        gaps = [c.dist for c in checker.data.contact[:checker.data.ncon] if {int(c.geom1), int(c.geom2)} == {hand, table}]
        self.assertEqual(len(gaps), 1)
        self.assertAlmostEqual(gaps[0], .011, delta=.002)
        self.assertIn('arm_table', checker.problems())
        with self.assertRaises(PlanningFailed) as failure:
            plan_grasp(engine, 'thick', PART_TABLE)
        self.assertIn('arm_table', failure.exception.rejected)

    def test_an_episode_with_a_correction_succeeds_and_repeats_byte_for_byte(self):
        case = Case('box_step-hard-0_thick', BASE, 'thick')
        policy = GraspTeacherPolicy(correction_share=1.)
        with tempfile.TemporaryDirectory() as folder:
            results = []
            for run in ('a', 'b'):
                result = run_eval_episode(self.engine, case, policy, Path(folder)/run, keyframe_every=0,
                                          horizon=MAX_TICKS)
                results.append(result)
                self.assertTrue(result['metrics']['success'], result['metrics']['failure_reasons'])
                plan = result['policy']['plan']
                self.assertIsNotNone(plan['correction'])
                self.assertIn('correction_deviate', [move['name'] for move in plan['schedule']])
            for name in ('result.json', 'trace.jsonl'):
                self.assertEqual((Path(folder)/'a'/name).read_bytes(), (Path(folder)/'b'/name).read_bytes())


if __name__ == '__main__':
    unittest.main()
