"""Parametric objects (phase A): sampling, part tables and the physical constraints of design 3.2 (NumPy only)."""
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from robolab.objects import (CATEGORY_CLASSES, OBJECT_BODY, Bottle, Dumbbell, Flashlight, FryingPan, Hammer, Mug,
                             Saucepan, SprayCan, Tumbler, object_from_description)
from robolab.objects.shapes import octagon_prism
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
        self.assertEqual(set(CATEGORY_CLASSES), {'mug', 'tumbler', 'bottle', 'hammer', 'frying_pan', 'flashlight',
                                                 'spray_can', 'saucepan', 'dumbbell',
                                                 'l_block', 'knobbed_block', 'peg_board', 'stepped_tower',
                                                 'round_end_bar', 'step_block', 'post_board', 't_block',
                                                 'block_cluster'})   # phase C
        for cls in CATEGORY_CLASSES.values():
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


def extent(target, part):
    boxes = [geom.aabb() for geom in target.geoms() if geom.part == part]
    return np.min([low for low, _ in boxes], axis=0), np.max([high for _, high in boxes], axis=0)


class A3CategoryTests(unittest.TestCase):
    def test_part_tables(self):
        expected = {Bottle: ['cap', 'neck', 'body'], Hammer: ['handle', 'head'], FryingPan: ['handle', 'other'],
                    Flashlight: ['head', 'handle']}
        for cls, types in expected.items():
            for target in samples(cls)[:20]:
                table = target.part_table()
                self.assertEqual([part.part_type for part in table.parts], types)
                self.assertEqual(sum(len(part.geoms) for part in table.parts), len(target.geoms()))
                self.assertAlmostEqual(target.bounds()[0][2], 0., places=12)          # resting on the table
        self.assertEqual(FryingPan().part_table().askable_types(), ('handle',))     # the pan is never asked for

    def test_bottles(self):
        for bottle in samples(Bottle):
            self.assertTrue(.050 <= bottle.body_diameter_m <= .070 and .160 <= bottle.height_m <= .220)
            self.assertTrue(.025 <= bottle.neck_diameter_m <= .035)
            geoms = {geom.name: geom for geom in bottle.geoms()}
            feet = [geom for name, geom in geoms.items() if name.startswith('foot')]
            self.assertEqual(len(feet), 12)
            self.assertAlmostEqual(z_range(feet)[0], 0., places=12)
            self.assertAlmostEqual(geoms['body'].aabb()[0][2], .001, places=12)   # the cylinder floats on its feet
            self.assertAlmostEqual(z_range(list(geoms.values()))[1], bottle.height_m, places=12)
            _, neck_bottom, cap_bottom = bottle.levels()
            self.assertAlmostEqual(cap_bottom-neck_bottom, bottle.neck_length_m, places=12)
            self.assertGreater(bottle.levels()[0], .055)                               # a real body under the shoulder
            for part in ('body', 'neck', 'cap'):
                low, high = extent(bottle, part)
                self.assertLessEqual(high[0]-low[0], .07+1e-9)
        bottle = Bottle(cap_color='red', color='sky')
        self.assertNotEqual(bottle.part_rgba('cap'), bottle.part_rgba('body'))

    def test_hammers(self):
        for hammer in samples(Hammer):
            self.assertTrue(.030 <= hammer.handle_across_m <= .035 and .180 <= hammer.handle_length_m <= .250)
            self.assertGreaterEqual(hammer.head_height_m, hammer.handle_across_m)
            self.assertTrue(.090 <= hammer.head_length_m <= .120 and .030 <= hammer.head_width_m <= .040)
            low, high = extent(hammer, 'handle')
            self.assertAlmostEqual(high[2]-low[2], hammer.handle_across_m, places=9)
            self.assertGreaterEqual(low[2], -1e-12)
        self.assertEqual(Hammer(head_density=3000.).part_density('head'), 3000.)

    def test_frying_pans(self):
        for pan in samples(FryingPan):
            self.assertTrue(.160 <= pan.diameter_m <= .220 and .035 <= pan.wall_height_m <= .050)
            walls = [geom for geom in pan.geoms() if geom.name.startswith('wall')]
            floor = [geom for geom in pan.geoms() if geom.name == 'floor']
            self.assertAlmostEqual(z_range(walls)[0], 0., places=12)
            self.assertAlmostEqual(z_range(floor)[0], .001, places=12)
            low, high = extent(pan, 'handle')
            self.assertGreater(low[2], 0.)                                             # the handle is off the table
            self.assertLessEqual(pan.handle_width_m, .07)

    def test_flashlights_and_octagons(self):
        for light in samples(Flashlight):
            self.assertTrue(.045 <= light.head_across_m <= .060 and .030 <= light.body_across_m <= .035)
            low, high = extent(light, 'head')
            self.assertAlmostEqual(high[2]-low[2], light.head_across_m, places=9)
            low, high = extent(light, 'handle')
            self.assertAlmostEqual(high[1]-low[1], light.body_across_m, places=9)     # a face down means faces on the sides too
        for geom in octagon_prism('o', 'p', 0., .1, .04, .003, .02):
            normal = np.asarray(geom.pos[1:])-[0., .02]
            normal /= np.linalg.norm(normal)
            outer = np.asarray(geom.pos[1:])-[0., .02]+normal*geom.size[2]
            self.assertAlmostEqual(float(np.linalg.norm(outer)), .02, places=12)      # outer faces at across/2


class A4CategoryTests(unittest.TestCase):
    """The held-out categories (design 3.4): spray can, saucepan, dumbbell."""

    def test_part_tables(self):
        expected = {SprayCan: ['cap', 'body'], Saucepan: ['handle', 'other'], Dumbbell: ['handle', 'other']}
        for cls, types in expected.items():
            for target in samples(cls)[:20]:
                table = target.part_table()
                self.assertEqual([part.part_type for part in table.parts], types)
                self.assertEqual(sum(len(part.geoms) for part in table.parts), len(target.geoms()))
                self.assertAlmostEqual(target.bounds()[0][2], 0., places=12)          # resting on the table
        self.assertEqual(SprayCan().part_table().askable_types(), ('cap', 'body'))
        self.assertEqual(Saucepan().part_table().askable_types(), ('handle',))
        self.assertEqual(Dumbbell().part_table().askable_types(), ('handle',))

    def test_spray_cans(self):
        for can in samples(SprayCan):
            self.assertTrue(.050 <= can.diameter_m <= .065 and .140 <= can.height_m <= .200)
            self.assertTrue(.030 <= can.cap_height_m <= .045 and 0. <= can.cap_inset_m <= .002)
            geoms = {geom.name: geom for geom in can.geoms()}
            walls = [geom for name, geom in geoms.items() if name.startswith('body_')]
            self.assertEqual(len(walls), 24)
            self.assertAlmostEqual(z_range(walls)[0], 0., places=12)                    # the wall stands on the table
            self.assertAlmostEqual(geoms['floor'].aabb()[0][2], .001, places=12)        # the floor floats
            self.assertAlmostEqual(z_range(list(geoms.values()))[1], can.height_m, places=12)
            body_low, body_high = extent(can, 'body')
            cap_low, cap_high = extent(can, 'cap')
            self.assertAlmostEqual(cap_low[2], can.height_m-can.cap_height_m, places=12)
            self.assertLessEqual(cap_high[0]-cap_low[0], body_high[0]-body_low[0]+1e-12)   # the cap is no wider
            self.assertLessEqual(body_high[0]-body_low[0], MAX_GRASP_WIDTH_M)
        can = SprayCan(color='red', cap_color='white')
        self.assertNotEqual(can.part_rgba('cap'), can.part_rgba('body'))

    def test_saucepans(self):
        for pan in samples(Saucepan):
            self.assertTrue(.150 <= pan.diameter_m <= .200 and .080 <= pan.wall_height_m <= .100)
            self.assertTrue(.180 <= pan.handle_length_m <= .240 and .005 <= pan.handle_drop_m <= .020)
            walls = [geom for geom in pan.geoms() if geom.name.startswith('wall')]
            self.assertAlmostEqual(z_range(walls)[0], 0., places=12)
            low, high = extent(pan, 'handle')
            self.assertGreater(low[2], .025)                                            # well off the table
            (_, z0), _ = pan.handle_axis()
            self.assertAlmostEqual(z0+pan.handle_height_m/2, pan.wall_height_m-pan.handle_drop_m, places=12)
            self.assertLessEqual(pan.handle_width_m, MAX_GRASP_WIDTH_M)
            centre = pan.centre_of_mass()
            self.assertLess(float(np.hypot(centre[0], centre[1])), .8*pan.diameter_m/2)   # it cannot tip onto the handle
        self.assertIs(CATEGORY_CLASSES['saucepan'], Saucepan)
        self.assertIs(CATEGORY_CLASSES['frying_pan'], FryingPan)                  # subclassing kept the frying pan

    def test_dumbbells(self):
        for bell in samples(Dumbbell):
            self.assertTrue(.030 <= bell.grip_across_m <= .035 and .100 <= bell.grip_length_m <= .140)
            self.assertTrue(.070 <= bell.weight_across_m <= .090 and .030 <= bell.weight_length_m <= .050)
            grip_low, grip_high = extent(bell, 'handle')
            self.assertAlmostEqual(grip_high[2]-grip_low[2], bell.grip_across_m, places=9)
            self.assertAlmostEqual(grip_high[1]-grip_low[1], bell.grip_across_m, places=9)  # faces on the sides
            self.assertGreater(grip_low[2], .015)                                       # the grip is off the table
            low, high = extent(bell, 'weights')
            self.assertAlmostEqual(low[2], 0., places=12)
            self.assertAlmostEqual(high[0]-low[0], bell.grip_length_m+2*bell.weight_length_m, places=12)
            self.assertTrue(np.allclose(bell.centre_of_mass()[:2], 0., atol=1e-12))     # symmetric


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



class OddShapeTests(unittest.TestCase):
    """Phase C (docs/DATA_GENERATOR_DESIGN_BC.md 2.2-2.5): the odd shapes keep the design's rules."""

    def test_generic_grasp_options_fit_the_hand_and_the_part(self):
        from robolab.grasp_teacher import MAX_PART_WIDTH_M
        from robolab.objects.base import (FINGERTIP_BELOW_SITE_M, PAD_ABOVE_SITE_M, PAD_BELOW_SITE_M, PAD_MARGIN_M,
                                          TABLE_GAP_M)
        from robolab.objects.odd_shapes import BlockCluster, KnobbedBlock, LBlock, PegBoard, SteppedTower

        from robolab.objects.odd_shapes import PostBoard, RoundEndBar, StepBlock, TBlock

        for cls in (LBlock, KnobbedBlock, PegBoard, SteppedTower, BlockCluster, RoundEndBar, StepBlock, PostBoard, TBlock):
            for target in samples(cls)[:40]:
                for part in target.part_table().parts:
                    options = target.grasp_options(part.name)
                    if not part.graspable:
                        continue
                    with self.subTest(category=cls.category, part=part.name):
                        self.assertTrue(options)                                    # every askable part can be held
                        geoms = {geom.name: geom for geom in target.geoms() if geom.part == part.name}
                        bottom = min(float(geom.aabb()[0][2]) for geom in geoms.values())
                        preferences = [option.preference for option in options]
                        self.assertEqual(preferences, sorted(preferences))          # the middle first
                        for option in options:
                            low, high = (float(value[2]) for value in geoms[option.geom].aabb())
                            z = option.position[2]
                            self.assertLessEqual(option.width_m, MAX_PART_WIDTH_M)
                            self.assertGreaterEqual(z-PAD_BELOW_SITE_M, low+PAD_MARGIN_M-1e-9)      # pads on the geom
                            self.assertLessEqual(z+PAD_ABOVE_SITE_M, high-PAD_MARGIN_M+1e-9)
                            self.assertGreaterEqual(z-FINGERTIP_BELOW_SITE_M, bottom+TABLE_GAP_M-1e-9)
                            self.assertAlmostEqual(option.closing[2], 0.)           # vertical approach
                            self.assertAlmostEqual(sum(v*v for v in option.closing), 1.)

    def test_a_ball_stands_on_a_neck_the_fingers_never_hold(self):
        from robolab.objects.odd_shapes import BALL_NECK_M, BlockCluster

        cluster = BlockCluster(top_kinds=('ball', 'cube'), piece_size_m=(.030, .032), piece_height_m=(.045, .032))
        ball = [geom for geom in cluster.geoms() if geom.part == 'ball']
        self.assertEqual(sorted(geom.name for geom in ball), ['ball', 'ball_neck'])
        options = cluster.grasp_options('ball')
        self.assertEqual({option.geom for option in options}, {'ball'})
        top = cluster.base_height_m
        for option in options:                     # the pads straddle the ball's middle, above the neck
            self.assertLess(option.position[2], top+BALL_NECK_M+.015)

    def test_askable_parts_fit_the_hand_and_differ_clearly(self):
        from robolab.objects.odd_shapes import KnobbedBlock, LBlock, PegBoard, SteppedTower

        for block in samples(LBlock):
            self.assertGreaterEqual(block.long_length_m, 1.6*block.short_length_m)     # long and short at a glance
            self.assertTrue(block.width_m <= .07 and block.height_m >= .03)
        for block in samples(KnobbedBlock):
            self.assertTrue(block.base_width_m <= .07 and block.base_height_m >= .03 and block.knob_diameter_m <= .07)
            # the knob stands off the middle and inside the base: the far side keeps a long stretch for the fingers
            near = block.base_length_m/2-abs(block.knob_offset_m)-block.knob_diameter_m/2
            far = block.base_length_m/2+abs(block.knob_offset_m)-block.knob_diameter_m/2
            self.assertTrue(near >= 0. and far >= .04, (near, far))
        boards = samples(PegBoard)
        self.assertEqual({board.round_first for board in boards}, {True, False})       # position does not tell
        for board in boards:
            self.assertLessEqual(board.peg_size_m, .07)
            self.assertGreaterEqual(board.peg_spacing_m-board.peg_size_m, .03)       # room for a finger between
            self.assertFalse(board.part_table().part('board').graspable)               # too low to hold (3.2)
        for tower in samples(SteppedTower):
            self.assertTrue(tower.bottom_side_m <= .07 and 3*tower.tier_height_m <= .10)
            self.assertTrue(tower.bottom_side_m > tower.middle_side_m > tower.top_side_m)

    def test_new_c1_categories_keep_their_contrasts(self):
        from robolab.objects.base import FINGER_HALF_WIDTH_M
        from robolab.objects.odd_shapes import ROUND_LIFT_M, PostBoard, RoundEndBar, StepBlock, TBlock

        for rod in samples(RoundEndBar):
            halves = {geom.name: geom for geom in rod.geoms()}
            self.assertAlmostEqual(halves['square_end'].size[0], halves['rounded_end'].size[0])   # same length
            self.assertAlmostEqual(float(halves['rounded_cap'].aabb()[0][2]), ROUND_LIFT_M)       # cap off the table
            self.assertTrue(rod.width_m <= .07 and rod.height_m >= .03)
        for block in samples(StepBlock):
            self.assertGreaterEqual(block.high_height_m-block.low_height_m, .025)
            self.assertTrue(block.width_m <= .07 and block.low_height_m >= .03)
        boards = samples(PostBoard)
        self.assertEqual({board.tall_first for board in boards}, {True, False})          # position does not tell
        for board in boards:
            self.assertGreaterEqual(board.tall_height_m-board.short_height_m, .02)
            self.assertGreaterEqual(board.post_spacing_m-board.post_diameter_m, .03)
        for block in samples(TBlock):
            self.assertGreaterEqual(block.stem_length_m, 1.6*block.crossbar_length_m)
            # a grasp on the crossbar keeps the closing finger clear of the stem
            clear = block.width_m/2+FINGER_HALF_WIDTH_M+.005
            self.assertTrue(any(abs(option.position[1]) >= clear for option in block.grasp_options('short_arm')))

    def test_cluster_parts_are_named_by_kind_and_unique(self):
        from robolab.objects.odd_shapes import BlockCluster

        clusters = samples(BlockCluster)
        for cluster in clusters:
            names = [part.name for part in cluster.part_table().parts]
            self.assertEqual(len(names), len(set(names)))                              # one part per name
            self.assertGreaterEqual(len(names), 2)
            self.assertEqual(names[-1], 'base')
            for kind, size in zip(cluster.top_kinds, cluster.piece_size_m):
                self.assertTrue(not kind or size <= .07)
        self.assertEqual({kind for cluster in clusters for kind in cluster.top_kinds if kind},
                         {'ball', 'round_post', 'square_post', 'cube'})
        self.assertTrue(any(cluster.side_arm_m for cluster in clusters))

    def test_one_colour_per_object(self):
        from robolab.objects.odd_shapes import (BlockCluster, KnobbedBlock, LBlock, PegBoard, PostBoard, RoundEndBar,
                                                StepBlock, SteppedTower, TBlock)

        for cls in (LBlock, KnobbedBlock, PegBoard, SteppedTower, BlockCluster, RoundEndBar, StepBlock, PostBoard, TBlock):
            for target in samples(cls)[:20]:
                table = target.part_table()
                self.assertEqual({target.part_rgba(part.name) for part in table.parts}, {target.rgba()})



class AcceptanceDrawTests(unittest.TestCase):
    """scripts/evaluate_object_teacher.py: a block cluster is drawn until it has the part under test."""

    def test_clusters_are_drawn_with_the_part_and_others_keep_their_keys(self):
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location(
            'evaluate_object_teacher', Path(__file__).resolve().parents[1]/'scripts'/'evaluate_object_teacher.py')
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        for kind in ('ball', 'round_post', 'square_post', 'cube', 'side_arm', 'base'):
            for index in range(5):
                key, scene = script.draw_scene('block_cluster', kind, index)
                self.assertIn(kind, {part.part_type for part in scene.part_table.parts})
                self.assertTrue(key.startswith(f'teacher/block_cluster/{kind}/{index}'))
                self.assertEqual(script.draw_scene('block_cluster', kind, index)[0], key)       # reproducible
        for category, part in (('mug', 'handle'), ('l_block', 'short_arm'), ('stepped_tower', 'middle_tier')):
            self.assertEqual(script.draw_scene(category, part, 3)[0], f'teacher/{category}/{part}/3')


if __name__ == '__main__':
    unittest.main()
