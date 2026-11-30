"""Generic rule teacher: grasp geometry, timing and seeded corrections (NumPy only; no simulator)."""
import math
import unittest

import numpy as np

from robolab.grasp_teacher import (ARRIVE_S, CLOSE_S, CORRECTION_HOLD_S, CORRECTION_OFFSET_M, CORRECTION_TURN_DEG,
                                   DESCENT_FRACTION, GRASP_ABOVE_CENTRE_M, HOLD_S, MAX_PART_WIDTH_M, MIN_MOVE_S,
                                   PAD_HALF_LENGTH_M, PERIOD_S, POSITIONS, PRE_GRASP_M, SPEED_M_S, TRANSIT_FRACTION,
                                   Candidate, build_moves, compress, correction_settings, geom_candidates,
                                   grasp_rotation, move_ticks, rotation_angle, shape_options, vertical_extent)


def turn_z(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


DOWN_X = grasp_rotation((1., 0., 0.))


class ShapeTests(unittest.TestCase):
    def test_box_lying_flat_offers_both_side_pairs(self):
        options = shape_options('box', (.04, .02, .03), turn_z(30.))
        self.assertEqual(len(options), 2)
        widths = sorted(round(width, 6) for _, width, _, _ in options)
        self.assertEqual(widths, [.04, .08])
        for closing, width, along, half in options:
            self.assertAlmostEqual(closing[2], 0.)
            self.assertAlmostEqual(float(closing @ along), 0.)
            self.assertAlmostEqual(half, .04 if math.isclose(width, .04) else .02)

    def test_lying_and_upright_cylinders(self):
        lying = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])        # cylinder axis along world x
        (closing, width, along, half), = shape_options('cylinder', (.025, .04), lying)
        np.testing.assert_allclose(np.abs(closing), [0., 1., 0.], atol=1e-12)
        np.testing.assert_allclose(np.abs(along), [1., 0., 0.], atol=1e-12)
        self.assertEqual((width, half), (.05, .04))
        upright = shape_options('cylinder', (.03, .05), np.eye(3))
        self.assertEqual(len(upright), 4)
        self.assertTrue(all(width == .06 and half == 0. for _, width, _, half in upright))
        self.assertEqual(shape_options('mesh', (.1, .1, .1), np.eye(3)), [])

    def test_candidates_positions_turns_and_width_limit(self):
        found, too_wide = geom_candidates('thin', 'g', 'box', (.035, .016, .02), (1., 2., .02), np.eye(3), DOWN_X)
        self.assertEqual(too_wide, [])             # .07 and .032 are both allowed
        found, too_wide = geom_candidates('thin', 'g', 'box', (.04, .016, .02), (1., 2., .02), np.eye(3), DOWN_X)
        self.assertEqual(too_wide, [.08])
        self.assertEqual(len(found), len(POSITIONS)*2)
        usable = .04-PAD_HALF_LENGTH_M
        offsets = sorted({round(c.position[0]-1., 6) for c in found})
        self.assertEqual(offsets, [round(-.5*usable, 6), 0., round(.5*usable, 6)])
        self.assertTrue(all(math.isclose(c.position[2], .02+GRASP_ABOVE_CENTRE_M) for c in found))
        turns = sorted({round(c.turn_rad, 6) for c in found})
        self.assertEqual(turns, [round(math.pi/2, 6)])      # closing along y is a quarter turn either way
        self.assertTrue(all(c.width_m <= MAX_PART_WIDTH_M for c in found))

    def test_grasp_rotation_and_heights(self):
        rotation = grasp_rotation((0., 1., 0.))
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(rotation[:, 0], [0., 1., 0.])
        np.testing.assert_allclose(rotation[:, 2], [0., 0., -1.])
        self.assertAlmostEqual(np.linalg.det(rotation), 1.)
        self.assertAlmostEqual(rotation_angle(DOWN_X, grasp_rotation((-1., 0., 0.))), math.pi)
        self.assertAlmostEqual(vertical_extent('box', (.04, .02, .03), turn_z(40.)), .03)
        lying = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        self.assertAlmostEqual(vertical_extent('cylinder', (.025, .04), lying), .025)
        self.assertAlmostEqual(vertical_extent('cylinder', (.025, .04), np.eye(3)), .04)
        self.assertAlmostEqual(vertical_extent('ellipsoid', (.05, .03, .02), np.eye(3)), .02)


class TimingTests(unittest.TestCase):
    def test_move_times_follow_distance_with_a_floor(self):
        self.assertEqual(move_ticks(0., 0., SPEED_M_S), round((MIN_MOVE_S+ARRIVE_S)/PERIOD_S))
        self.assertEqual(move_ticks(.6, 0., SPEED_M_S), round((.6/SPEED_M_S+ARRIVE_S)/PERIOD_S))
        self.assertGreater(move_ticks(0., math.pi, SPEED_M_S), move_ticks(0., 0., SPEED_M_S))

    def test_moves_go_up_over_down_close_lift_hold(self):
        candidate = Candidate('thin', 'g', (.0, .3, .76), (1., 0., 0.), .03, 0.)
        moves = build_moves(np.array([-.2, 0., .85]), DOWN_X, candidate, safe_z=.95)
        self.assertEqual([m.name for m in moves], ['rise', 'transit', 'approach', 'descend', 'close', 'lift', 'hold'])
        self.assertEqual(moves[0].position[2], .95)
        np.testing.assert_allclose(moves[3].position, candidate.position)
        self.assertAlmostEqual(moves[2].position[2], .76+PRE_GRASP_M)
        self.assertEqual([m.gripper_open for m in moves], [True, True, True, True, False, False, False])
        self.assertEqual(moves[4].ticks, round(CLOSE_S/PERIOD_S))
        self.assertEqual(moves[6].ticks, round(HOLD_S/PERIOD_S))
        high = build_moves(np.array([-.2, 0., 1.1]), DOWN_X, candidate, safe_z=.95)
        self.assertEqual([m.name for m in high][:2], ['transit', 'approach'])

    def test_compress_fits_the_budget(self):
        candidate = Candidate('thin', 'g', (.5, .4, .76), (1., 0., 0.), .03, 0.)
        moves = build_moves(np.array([-.5, -.4, .85]), DOWN_X, candidate, safe_z=.95)
        total = sum(m.ticks for m in moves)
        squeezed = compress(moves, total-40)
        self.assertLessEqual(sum(m.ticks for m in squeezed), total-40)


class CorrectionTests(unittest.TestCase):
    def test_seeded_share_and_ranges(self):
        chosen = [correction_settings(f'scene-{index}_thick') for index in range(3000)]
        picked = [c for c in chosen if c]
        self.assertAlmostEqual(len(picked)/len(chosen), .2, delta=.025)
        self.assertEqual(chosen[:50], [correction_settings(f'scene-{index}_thick') for index in range(50)])
        self.assertIsNone(correction_settings('scene-1_thick', share=0.))
        for settings in picked:
            low, high = TRANSIT_FRACTION if settings['segment'] == 'transit' else DESCENT_FRACTION
            self.assertTrue(low <= settings['fraction'] <= high)
            low, high = CORRECTION_OFFSET_M if settings['kind'] == 'offset' else CORRECTION_TURN_DEG
            self.assertTrue(low <= settings['magnitude'] <= high)
            self.assertTrue(CORRECTION_HOLD_S[0] <= settings['hold_s'] <= CORRECTION_HOLD_S[1])
        kinds = {(c['segment'], c['kind']) for c in picked}
        self.assertEqual(kinds, {('transit', 'offset'), ('transit', 'turn'), ('descend', 'offset'), ('descend', 'turn')})


if __name__ == '__main__':
    unittest.main()
